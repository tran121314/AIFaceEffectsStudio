#include <metal_stdlib>
using namespace metal;

struct QuadVertexOut {
    float4 position [[position]];
    float2 uv;
};

struct AvatarVertexIn {
    float2 positionNDC;
    float2 uv;
    float2 cameraUV;
    float2 depthAndAlpha;
    float2 featureAndMouth;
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
    int stylizationMode;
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

// 64-byte uniform block for 60 FPS Neural InSwapper-128 Bicubic + Live Polygon Hull + Hair Occlusion
struct NeuralSwapUniforms {
    float4 affineRow0;        // patchUV.x = dot(affineRow0.xy, camUV) + affineRow0.z
    float4 affineRow1;        // patchUV.y = dot(affineRow1.xy, camUV) + affineRow1.z
    float4 invAffineRow0;     // camUV.x   = dot(invAffineRow0.xy, patchUV) + invAffineRow0.z
    float4 invAffineRow1;     // camUV.y   = dot(invAffineRow1.xy, patchUV) + invAffineRow1.z
    float opacity;
    float colorMatchStrength;
    float sharpness;
    float featherRadius;
    int hasLiveHull;
    int pad0;
    int pad1;
    int pad2;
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

// 16-tap Catmull-Rom Bicubic interpolation eliminating 128x128 bilinear pixel grid artifacts
static inline float4 catmullRomWeights(float t) {
    float t2 = t * t;
    float t3 = t2 * t;
    return float4(
        -0.5 * t3 + t2 - 0.5 * t,
         1.5 * t3 - 2.5 * t2 + 1.0,
        -1.5 * t3 + 2.0 * t2 + 0.5 * t,
         0.5 * t3 - 0.5 * t2
    );
}

static inline float3 sampleCatmullRom128(texture2d<float> tex, float2 uv) {
    constexpr sampler sNearest(mag_filter::nearest, min_filter::nearest, address::clamp_to_edge);
    constexpr float2 texSize = float2(128.0, 128.0);
    constexpr float2 invSize = float2(1.0 / 128.0, 1.0 / 128.0);
    float2 pos = uv * texSize - 0.5;
    float2 base = floor(pos);
    float2 frac = pos - base;
    float4 wx = catmullRomWeights(frac.x);
    float4 wy = catmullRomWeights(frac.y);

    float3 sum = float3(0.0);
    for (int j = -1; j <= 2; ++j) {
        float vCoord = (base.y + float(j) + 0.5) * invSize.y;
        float3 rowSum =
            tex.sample(sNearest, float2((base.x - 0.5) * invSize.x, vCoord)).rgb * wx.x +
            tex.sample(sNearest, float2((base.x + 0.5) * invSize.x, vCoord)).rgb * wx.y +
            tex.sample(sNearest, float2((base.x + 1.5) * invSize.x, vCoord)).rgb * wx.z +
            tex.sample(sNearest, float2((base.x + 2.5) * invSize.x, vCoord)).rgb * wx.w;
        sum += rowSum * wy[j + 1];
    }
    return clamp(sum, 0.0, 1.0);
}

// Exact 2D Signed Distance to 16-vertex live anatomical jawline + forehead polygon (negative inside)
static inline float sdPolygon16(float2 p, constant float2* v) {
    float d = dot(p - v[0], p - v[0]);
    float s = 1.0;
    for (int i = 0, j = 15; i < 16; j = i, ++i) {
        float2 e = v[j] - v[i];
        float2 w = p - v[i];
        float denom = max(dot(e, e), 1e-6);
        float2 b = w - e * clamp(dot(w, e) / denom, 0.0, 1.0);
        d = min(d, dot(b, b));
        bool3 c = bool3(p.y >= v[i].y, p.y < v[j].y, e.x * w.y > e.y * w.x);
        if (all(c) || all(!c)) {
            s *= -1.0;
        }
    }
    return s * sqrt(d);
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

fragment float4 neural_swap_composite_fragment(
    QuadVertexOut in [[stage_in]],
    texture2d<float> neuralTex [[texture(0)]],
    texture2d<float> cameraTex [[texture(1)]],
    constant NeuralSwapUniforms& u [[buffer(0)]],
    constant float2* hullPoints [[buffer(1)]]
) {
    float2 camUV = clamp(in.uv, float2(0.0), float2(1.0));
    float2 patchUV = float2(
        dot(u.affineRow0.xy, camUV) + u.affineRow0.z,
        dot(u.affineRow1.xy, camUV) + u.affineRow1.z
    );

    if (patchUV.x < 0.04 || patchUV.x > 0.96 || patchUV.y < 0.04 || patchUV.y > 0.96) {
        return float4(0.0);
    }

    // 1. Tight Anatomical Face Mask: uses live 16-point jawline + brow polygon so cheeks NEVER bulge outside real jaw!
    float faceMask;
    if (u.hasLiveHull != 0) {
        float sd = sdPolygon16(patchUV, hullPoints);
        float featherW = clamp(u.featherRadius * 0.55, 0.045, 0.14);
        faceMask = smoothstep(0.0, featherW, -sd);
    } else {
        float2 ellip = (patchUV - float2(0.50, 0.56)) / float2(0.33, 0.37);
        faceMask = 1.0 - smoothstep(0.74, 1.0, length(ellip));
    }

    float borderDist = min(min(patchUV.x, 1.0 - patchUV.x), min(patchUV.y, 1.0 - patchUV.y));
    faceMask *= smoothstep(0.04, 0.13, borderDist);
    if (faceMask <= 0.002) {
        return float4(0.0);
    }

    constexpr sampler sLinear(mag_filter::linear, min_filter::linear, address::clamp_to_edge);

    // 2. Real-time Forehead Hair / Bangs Occlusion (XSeg-style dark hair preservation above eyebrows)
    float3 liveExact = cameraTex.sample(sLinear, camUV).rgb;
    float2 cheekL_UV = float2(
        dot(u.invAffineRow0.xy, float2(0.36, 0.58)) + u.invAffineRow0.z,
        dot(u.invAffineRow1.xy, float2(0.36, 0.58)) + u.invAffineRow1.z
    );
    float2 cheekR_UV = float2(
        dot(u.invAffineRow0.xy, float2(0.64, 0.58)) + u.invAffineRow0.z,
        dot(u.invAffineRow1.xy, float2(0.64, 0.58)) + u.invAffineRow1.z
    );
    float2 nose_UV = float2(
        dot(u.invAffineRow0.xy, float2(0.50, 0.54)) + u.invAffineRow0.z,
        dot(u.invAffineRow1.xy, float2(0.50, 0.54)) + u.invAffineRow1.z
    );
    float3 liveSkinRef = (
        cameraTex.sample(sLinear, clamp(cheekL_UV, 0.01, 0.99)).rgb +
        cameraTex.sample(sLinear, clamp(cheekR_UV, 0.01, 0.99)).rgb +
        cameraTex.sample(sLinear, clamp(nose_UV,   0.01, 0.99)).rgb
    ) / 3.0;

    float foreheadBangsZone = smoothstep(0.38, 0.25, patchUV.y);
    if (foreheadBangsZone > 0.01) {
        float lumSkin = max(luminance(liveSkinRef), 0.14);
        float lumHere = luminance(liveExact);
        // Dark hair bangs have significantly lower luminance than the user's illuminated cheek skin
        float notHair = smoothstep(lumSkin * 0.46, lumSkin * 0.72, lumHere);
        faceMask *= mix(1.0, notHair, foreheadBangsZone);
        if (faceMask <= 0.002) {
            return float4(0.0);
        }
    }

    // 3. Clean 16-Tap Catmull-Rom Bicubic Sampling + Edge-Only Luminance Crispness (ZERO sensor-noise dots!)
    float3 bicubicRGB = sampleCatmullRom128(neuralTex, patchUV);
    constexpr float step128 = 1.0 / 128.0;
    float3 blurNeural = (
        neuralTex.sample(sLinear, patchUV + float2(-step128, -step128)).rgb +
        neuralTex.sample(sLinear, patchUV + float2( step128, -step128)).rgb +
        neuralTex.sample(sLinear, patchUV + float2(-step128,  step128)).rgb +
        neuralTex.sample(sLinear, patchUV + float2( step128,  step128)).rgb
    ) * 0.25;
    float lumEdge = luminance(bicubicRGB) - luminance(blurNeural);
    // Thresholded luminance detail: sharpens eyes/lashes/nostrils/lips while keeping skin 100% smooth & pore-noise-free
    float edgeMask = smoothstep(0.012, 0.045, abs(lumEdge));
    float3 rgb = clamp(bicubicRGB + lumEdge * edgeMask * u.sharpness, 0.0, 1.0);

    // 4. 2-Zone Directional Left/Right Cheek Illumination & Skin-Tone Harmonization
    if (u.colorMatchStrength > 0.01) {
        float3 liveLeftCheek  = cameraTex.sample(sLinear, clamp(cheekL_UV, 0.01, 0.99)).rgb;
        float3 liveRightCheek = cameraTex.sample(sLinear, clamp(cheekR_UV, 0.01, 0.99)).rgb;
        float3 neuLeftCheek   = neuralTex.sample(sLinear, float2(0.36, 0.58)).rgb;
        float3 neuRightCheek  = neuralTex.sample(sLinear, float2(0.64, 0.58)).rgb;

        float3 leftRatio  = clamp(liveLeftCheek  / max(neuLeftCheek,  float3(0.08)), float3(0.74), float3(1.34));
        float3 rightRatio = clamp(liveRightCheek / max(neuRightCheek, float3(0.08)), float3(0.74), float3(1.34));
        float lrBlend = smoothstep(0.32, 0.68, patchUV.x);
        float3 directionalToneRatio = mix(leftRatio, rightRatio, lrBlend);

        float harmonizeWeight = mix(u.colorMatchStrength * 0.42, min(0.95, u.colorMatchStrength + 0.35), 1.0 - faceMask);
        rgb = mix(rgb, clamp(rgb * directionalToneRatio, 0.0, 1.0), harmonizeWeight);
    }

    return float4(rgb, clamp(faceMask * u.opacity, 0.0, 1.0));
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
        float matchWeight = clamp(u.colorMatchStrength, 0.0, 1.0);
        if (matchWeight > 0.005) {
            float3 srcLow = sampleSmoothLighting(maskTex, s, in.uv, float2(0.055, 0.055));
            float3 liveLow = sampleSmoothLighting(cameraTex, s, in.cameraUV, float2(0.032, 0.032));
            float3 colorRatio = clamp(liveLow / max(srcLow, float3(0.075)), float3(0.45), float3(1.85));
            float lumRatio = clamp(luminance(liveLow) / max(luminance(srcLow), 0.075), 0.55, 1.65);
            float3 effectiveRatio = mix(colorRatio, float3(lumRatio), clamp(in.featureKeepChroma, 0.0, 1.0));
            float3 relit = clamp(rgb * effectiveRatio, 0.0, 1.0);
            float edgeBoost = mix(1.0, min(1.0, matchWeight + 0.25), 1.0 - clamp(in.maskAlpha, 0.0, 1.0));
            rgb = mix(rgb, relit, clamp(matchWeight * edgeBoost, 0.0, 1.0));
        }

        if (in.mouthCavity > 0.02) {
            float3 liveMouth = cameraTex.sample(s, in.cameraUV).rgb;
            rgb = mix(rgb, liveMouth, clamp(in.mouthCavity, 0.0, 0.92));
        }

        float smoothContourAlpha = smoothstep(0.0, 1.0, clamp(in.maskAlpha, 0.0, 1.0));
        return float4(rgb, clamp(smoothContourAlpha * u.opacity, 0.0, 1.0));
    }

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
