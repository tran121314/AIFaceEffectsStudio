#include <metal_stdlib>
using namespace metal;

struct QuadVertexOut {
    float4 position [[position]];
    float2 uv;
};

// Exact 40-byte (5 x float2) layout matching Swift AvatarVertex
struct AvatarVertexIn {
    float2 positionNDC;
    float2 uv;
    float2 cameraUV;
    float2 depthAndAlpha;      // x = depth, y = maskAlpha
    float2 featureAndMouth;    // x = featureKeepChroma, y = mouthCavity
};

struct AvatarVertexOut {
    float4 position [[position]];
    float2 uv;
    float2 cameraUV;
    float depth;
    float maskAlpha;
    float featureKeepChroma;
    float mouthCavity;
};

struct PostFXUniforms {
    int stylizationMode;     // 0: None, 1: Cartoon, 2: Illustration, 3: Anime, 4: NeonOutline, 5: PixelArt, 6: CyberGrade, 7: BGBlur
    float effectIntensity;
    float glowIntensity;
    float outlineStrength;
    float splitPosition;
    int enableSplit;
    float2 faceCenter;
    float2 faceHalfSize;
    float timeSeconds;
    float padding;
};

// Exact 64-byte layout matching Swift AvatarMaskUniformsGPU
struct AvatarMaskUniforms {
    float opacity;
    float glowStrength;
    float featherRadius;
    float timeSeconds;
    float4 primaryColor;
    float4 accentColor;
    int isWireframeStyle;
    int isCustomImage;
    int isLandmarkMorph;
    float colorMatchStrength;
};

vertex QuadVertexOut fullscreen_quad_vertex(
    uint vid [[vertex_id]],
    constant float2& aspectScale [[buffer(0)]]
) {
    constexpr float2 positions[4] = {
        float2(-1.0, -1.0),
        float2( 1.0, -1.0),
        float2(-1.0,  1.0),
        float2( 1.0,  1.0)
    };
    float2 pos = positions[vid];
    float2 safeScale = max(aspectScale, float2(0.001));
    // Inverse Aspect-Fill mapping so camera feed has zero stretching and matches landmark NDC 1:1
    float2 uv = float2(
        (pos.x / safeScale.x + 1.0) * 0.5,
        (1.0 - pos.y / safeScale.y) * 0.5
    );
    QuadVertexOut out;
    out.position = float4(pos, 0.0, 1.0);
    out.uv = uv;
    return out;
}

static inline float luminance(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

fragment float4 postfx_stylize_fragment(
    QuadVertexOut in [[stage_in]],
    texture2d<float> sourceTex [[texture(0)]],
    constant PostFXUniforms& u [[buffer(0)]]
) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 uv = clamp(in.uv, float2(0.0), float2(1.0));
    float4 original = sourceTex.sample(s, uv);

    if (u.enableSplit != 0 && uv.x < u.splitPosition) {
        if (abs(uv.x - u.splitPosition) < 0.003) {
            return float4(0.0, 0.92, 1.0, 1.0);
        }
        return original;
    }

    float intensity = clamp(u.effectIntensity, 0.0, 1.0);
    if (u.stylizationMode == 0 || intensity <= 0.001) {
        return original;
    }

    float2 texel = 1.0 / float2(sourceTex.get_width(), sourceTex.get_height());
    float3 color = original.rgb;

    if (u.stylizationMode == 1 || u.stylizationMode == 2 || u.stylizationMode == 3) {
        float levels = (u.stylizationMode == 3) ? 7.0 : 5.0;
        float3 quant = floor(color * levels + 0.5) / levels;

        float lTL = luminance(sourceTex.sample(s, uv + float2(-texel.x, -texel.y)).rgb);
        float lTR = luminance(sourceTex.sample(s, uv + float2( texel.x, -texel.y)).rgb);
        float lBL = luminance(sourceTex.sample(s, uv + float2(-texel.x,  texel.y)).rgb);
        float lBR = luminance(sourceTex.sample(s, uv + float2( texel.x,  texel.y)).rgb);
        float gx = (lTR + lBR) - (lTL + lBL);
        float gy = (lBL + lBR) - (lTL + lTR);
        float edge = clamp(sqrt(gx * gx + gy * gy) * (2.5 + u.outlineStrength * 4.0), 0.0, 1.0);

        float3 stylized = quant * (1.0 - edge * 0.85);
        color = mix(color, stylized, intensity);
    } else if (u.stylizationMode == 4) {
        float3 cL = sourceTex.sample(s, uv - float2(texel.x * 1.5, 0.0)).rgb;
        float3 cR = sourceTex.sample(s, uv + float2(texel.x * 1.5, 0.0)).rgb;
        float3 cU = sourceTex.sample(s, uv - float2(0.0, texel.y * 1.5)).rgb;
        float3 cD = sourceTex.sample(s, uv + float2(0.0, texel.y * 1.5)).rgb;
        float edge = length(cR - cL) + length(cD - cU);
        float3 neonColor = mix(float3(0.05, 0.95, 1.0), float3(1.0, 0.12, 0.78), 0.5 + 0.5 * sin(uv.y * 6.0 + u.timeSeconds * 2.0));
        float3 outCol = color * 0.25 + neonColor * clamp(edge * (2.2 + u.glowIntensity * 2.0), 0.0, 1.5);
        color = mix(color, outCol, intensity);
    } else if (u.stylizationMode == 5) {
        float block = max(4.0, 16.0 * intensity);
        float2 dims = float2(sourceTex.get_width(), sourceTex.get_height());
        float2 pixelUV = floor(uv * dims / block) * block / dims;
        float3 pix = sourceTex.sample(s, pixelUV).rgb;
        pix = floor(pix * 8.0 + 0.5) / 8.0;
        color = mix(color, pix, intensity);
    } else if (u.stylizationMode == 6) {
        float3 graded = float3(
            pow(color.r, 1.08) * 0.92 + 0.06,
            pow(color.g, 0.94) * 1.05,
            pow(color.b, 0.86) * 1.18
        );
        float lum = luminance(graded);
        float3 bloom = max(graded - 0.7, 0.0) * (0.4 + u.glowIntensity * 0.8);
        color = mix(color, clamp(graded + bloom * lum, 0.0, 1.0), intensity);
    } else if (u.stylizationMode == 7) {
        float2 d = (uv - u.faceCenter) / max(u.faceHalfSize * 1.45, float2(0.08));
        float dist = length(d);
        float blurMask = smoothstep(0.85, 1.35, dist) * intensity;
        if (blurMask > 0.01) {
            float3 acc = float3(0.0);
            float radius = 5.0 * blurMask;
            for (int y = -2; y <= 2; ++y) {
                for (int x = -2; x <= 2; ++x) {
                    acc += sourceTex.sample(s, uv + float2(x, y) * texel * radius).rgb;
                }
            }
            color = mix(color, acc / 25.0, blurMask);
        }
    }

    return float4(color, 1.0);
}

vertex AvatarVertexOut avatar_mask_vertex(
    const device AvatarVertexIn* vertices [[buffer(0)]],
    uint vid [[vertex_id]]
) {
    AvatarVertexIn v = vertices[vid];
    AvatarVertexOut out;
    out.position = float4(v.positionNDC, 0.0, 1.0);
    out.uv = v.uv;
    out.cameraUV = v.cameraUV;
    out.depth = v.depthAndAlpha.x;
    out.maskAlpha = v.depthAndAlpha.y;
    out.featureKeepChroma = v.featureAndMouth.x;
    out.mouthCavity = v.featureAndMouth.y;
    return out;
}

// Wide 9-tap low-frequency illumination estimator for Quotient-Image skin & shadow transfer
static inline float3 sampleSmoothLighting(texture2d<float> tex, sampler s, float2 centerUV, float2 radiusUV) {
    float3 sum = tex.sample(s, centerUV).rgb * 2.0;
    constexpr float2 offsets[8] = {
        float2( 1.0,  0.0), float2(-1.0,  0.0),
        float2( 0.0,  1.0), float2( 0.0, -1.0),
        float2( 0.7,  0.7), float2(-0.7,  0.7),
        float2( 0.7, -0.7), float2(-0.7, -0.7)
    };
    for (int i = 0; i < 8; ++i) {
        float2 sampleUV = clamp(centerUV + offsets[i] * radiusUV, float2(0.02), float2(0.98));
        sum += tex.sample(s, sampleUV).rgb;
    }
    return sum / 10.0;
}

fragment float4 avatar_mask_fragment(
    AvatarVertexOut in [[stage_in]],
    texture2d<float> maskTex [[texture(0)]],
    texture2d<float> cameraTex [[texture(1)]],
    constant AvatarMaskUniforms& u [[buffer(0)]]
) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float4 texSample = maskTex.sample(s, in.uv);
    float3 rgb = texSample.rgb;

    if (u.isLandmarkMorph != 0) {
        // Real-time 90-vertex Delaunay Face Morph with Quotient-Image Skin Tone & Room Lighting Fusion
        float matchWeight = clamp(u.colorMatchStrength, 0.0, 1.0);
        if (matchWeight > 0.005) {
            float3 srcLow = sampleSmoothLighting(maskTex, s, in.uv, float2(0.055, 0.055));
            float3 liveLow = sampleSmoothLighting(cameraTex, s, in.cameraUV, float2(0.032, 0.032));

            // Full RGB quotient matches both skin chrominance and 3D room shadow gradients
            float3 colorRatio = clamp(liveLow / max(srcLow, float3(0.075)), float3(0.45), float3(1.85));
            // Scalar luminance ratio keeps eye sclera & iris natural without tinting eye whites
            float lumRatio = clamp(luminance(liveLow) / max(luminance(srcLow), 0.075), 0.55, 1.65);

            float3 effectiveRatio = mix(colorRatio, float3(lumRatio), clamp(in.featureKeepChroma, 0.0, 1.0));
            float3 relit = clamp(rgb * effectiveRatio, 0.0, 1.0);

            // Strengthen color fusion automatically toward outer jawline/forehead edge so seams vanish completely
            float edgeBoost = mix(1.0, min(1.0, matchWeight + 0.25), 1.0 - clamp(in.maskAlpha, 0.0, 1.0));
            rgb = mix(rgb, relit, clamp(matchWeight * edgeBoost, 0.0, 1.0));
        }

        // Natural oral cavity blending when live user opens mouth wider than source photo
        if (in.mouthCavity > 0.02) {
            float3 liveMouth = cameraTex.sample(s, in.cameraUV).rgb;
            rgb = mix(rgb, liveMouth, clamp(in.mouthCavity, 0.0, 0.92));
        }

        float smoothContourAlpha = smoothstep(0.0, 1.0, clamp(in.maskAlpha, 0.0, 1.0));
        return float4(rgb, clamp(smoothContourAlpha * u.opacity, 0.0, 1.0));
    }

    // Procedural 3D / Sticker AR Mask mode
    float2 centered = (in.uv - 0.5) * 2.0;
    float radial = length(centered);
    float feather = clamp((1.0 - radial) / max(u.featherRadius, 0.05), 0.0, 1.0);

    if (u.isWireframeStyle != 0 && u.isCustomImage == 0) {
        float pulse = 0.85 + 0.15 * sin(u.timeSeconds * 4.0 + in.uv.y * 12.0);
        rgb += u.accentColor.rgb * u.glowStrength * 0.25 * pulse * (1.0 - in.depth);
    }

    float shade = 0.86 + 0.14 * clamp(in.depth * 3.0, 0.0, 1.0);
    rgb *= shade;

    float finalAlpha = texSample.a * in.maskAlpha * feather * u.opacity;
    return float4(rgb, clamp(finalAlpha, 0.0, 1.0));
}
