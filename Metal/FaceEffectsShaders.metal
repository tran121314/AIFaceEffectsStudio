#include <metal_stdlib>
using namespace metal;

struct QuadVertexOut {
    float4 position [[position]];
    float2 uv;
};

struct AvatarVertexIn {
    float2 positionNDC;
    float2 uv;
    float depth;
    float maskAlpha;
};

struct AvatarVertexOut {
    float4 position [[position]];
    float2 uv;
    float depth;
    float maskAlpha;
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

struct AvatarMaskUniforms {
    float opacity;
    float glowStrength;
    float featherRadius;
    float timeSeconds;
    float4 primaryColor;
    float4 accentColor;
    int isWireframeStyle;
    int isCustomImage;
    float2 padding;
};

vertex QuadVertexOut fullscreen_quad_vertex(uint vid [[vertex_id]]) {
    constexpr float2 positions[4] = {
        float2(-1.0, -1.0),
        float2( 1.0, -1.0),
        float2(-1.0,  1.0),
        float2( 1.0,  1.0)
    };
    constexpr float2 uvs[4] = {
        float2(0.0, 1.0),
        float2(1.0, 1.0),
        float2(0.0, 0.0),
        float2(1.0, 0.0)
    };
    QuadVertexOut out;
    out.position = float4(positions[vid], 0.0, 1.0);
    out.uv = uvs[vid];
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
    float2 uv = in.uv;
    float4 original = sourceTex.sample(s, uv);

    // Before/After split screen: left side shows original unmodified feed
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
        // Cartoon / Illustration / Anime Cel-Shading + Sobel Outline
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
        // Neon Outline + Glow
        float3 cL = sourceTex.sample(s, uv - float2(texel.x * 1.5, 0.0)).rgb;
        float3 cR = sourceTex.sample(s, uv + float2(texel.x * 1.5, 0.0)).rgb;
        float3 cU = sourceTex.sample(s, uv - float2(0.0, texel.y * 1.5)).rgb;
        float3 cD = sourceTex.sample(s, uv + float2(0.0, texel.y * 1.5)).rgb;
        float edge = length(cR - cL) + length(cD - cU);
        float3 neonColor = mix(float3(0.05, 0.95, 1.0), float3(1.0, 0.12, 0.78), 0.5 + 0.5 * sin(uv.y * 6.0 + u.timeSeconds * 2.0));
        float3 outCol = color * 0.25 + neonColor * clamp(edge * (2.2 + u.glowIntensity * 2.0), 0.0, 1.5);
        color = mix(color, outCol, intensity);
    } else if (u.stylizationMode == 5) {
        // Pixel Art
        float block = max(4.0, 16.0 * intensity);
        float2 pixelUV = floor(uv * float2(sourceTex.get_width(), sourceTex.get_height()) / block) * block / float2(sourceTex.get_width(), sourceTex.get_height());
        float3 pix = sourceTex.sample(s, pixelUV).rgb;
        pix = floor(pix * 8.0 + 0.5) / 8.0;
        color = mix(color, pix, intensity);
    } else if (u.stylizationMode == 6) {
        // Cyber Color Grading + Subtle Bloom
        float3 graded = float3(
            pow(color.r, 1.08) * 0.92 + 0.06,
            pow(color.g, 0.94) * 1.05,
            pow(color.b, 0.86) * 1.18
        );
        float lum = luminance(graded);
        float3 bloom = max(graded - 0.7, 0.0) * (0.4 + u.glowIntensity * 0.8);
        color = mix(color, clamp(graded + bloom * lum, 0.0, 1.0), intensity);
    } else if (u.stylizationMode == 7) {
        // Background Blur preserving face oval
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
    out.depth = v.depth;
    out.maskAlpha = v.maskAlpha;
    return out;
}

fragment float4 avatar_mask_fragment(
    AvatarVertexOut in [[stage_in]],
    texture2d<float> maskTex [[texture(0)]],
    constant AvatarMaskUniforms& u [[buffer(0)]]
) {
    constexpr sampler s(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float4 texSample = maskTex.sample(s, in.uv);

    // Smooth elliptical edge feathering
    float2 centered = (in.uv - 0.5) * 2.0;
    float radial = length(centered);
    float feather = clamp((1.0 - radial) / max(u.featherRadius, 0.05), 0.0, 1.0);

    float3 rgb = texSample.rgb;
    if (u.isWireframeStyle != 0 && u.isCustomImage == 0) {
        float pulse = 0.85 + 0.15 * sin(u.timeSeconds * 4.0 + in.uv.y * 12.0);
        rgb += u.accentColor.rgb * u.glowStrength * 0.25 * pulse * (1.0 - in.depth);
    }

    // Subtle 3D dome shading for depth perception
    float shade = 0.84 + 0.16 * clamp(in.depth * 3.5, 0.0, 1.0);
    rgb *= shade;

    float finalAlpha = texSample.a * in.maskAlpha * feather * u.opacity;
    return float4(rgb, clamp(finalAlpha, 0.0, 1.0));
}
