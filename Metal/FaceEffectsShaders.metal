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

// 32-byte uniform block for Zero-Copy Metal GPU 256x256 Affine Face Crop (replaces CPU bilinear warp)
struct WarpCropUniforms {
    float4 invRow0; // srcUV.x = dot(invRow0.xy, patchUV) + invRow0.z
    float4 invRow1; // srcUV.y = dot(invRow1.xy, patchUV) + invRow1.z
};

// 96-byte uniform block for 60 FPS Neural HyperSwap-256 Bicubic + Live Polygon Hull + Neural Occlusion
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

// Zero-copy 0.04ms GPU affine crop into 256x256 IOSurface CVPixelBuffer with border replication
fragment float4 neural_warp_crop_fragment(
    QuadVertexOut in [[stage_in]],
    texture2d<float> cameraTex [[texture(0)]],
    constant WarpCropUniforms& u [[buffer(0)]]
) {
    constexpr sampler sLinear(mag_filter::linear, min_filter::linear, address::clamp_to_edge);
    float2 patchUV = clamp(in.uv, float2(0.0), float2(1.0));
    float2 srcUV = float2(
        dot(u.invRow0.xy, patchUV) + u.invRow0.z,
        dot(u.invRow1.xy, patchUV) + u.invRow1.z
    );
    float3 rgb = cameraTex.sample(sLinear, clamp(srcUV, float2(0.001), float2(0.999))).rgb;
    return float4(rgb, 1.0);
}

static inline float luminance(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

// 16-tap Catmull-Rom Bicubic interpolation for 256x256 RGBA (RGB + Neural Occlusion Mask)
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

static inline float4 sampleCatmullRom256(texture2d<float> tex, float2 uv) {
    constexpr sampler sNearest(mag_filter::nearest, min_filter::nearest, address::clamp_to_edge);
    constexpr float2 texSize = float2(256.0, 256.0);
    constexpr float2 invSize = float2(1.0 / 256.0, 1.0 / 256.0);
    float2 pos = uv * texSize - 0.5;
    float2 base = floor(pos);
    float2 frac = pos - base;
    float4 wx = catmullRomWeights(frac.x);
    float4 wy = catmullRomWeights(frac.y);

    float4 sum = float4(0.0);
    for (int j = -1; j <= 2; ++j) {
        float vCoord = (base.y + float(j) + 0.5) * invSize.y;
        float4 rowSum =
            tex.sample(sNearest, float2((base.x - 0.5) * invSize.x, vCoord)) * wx.x +
            tex.sample(sNearest, float2((base.x + 0.5) * invSize.x, vCoord)) * wx.y +
            tex.sample(sNearest, float2((base.x + 1.5) * invSize.x, vCoord)) * wx.z +
            tex.sample(sNearest, float2((base.x + 2.5) * invSize.x, vCoord)) * wx.w;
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

    if (patchUV.x < 0.03 || patchUV.x > 0.97 || patchUV.y < 0.03 || patchUV.y > 0.97) {
        return float4(0.0);
    }

    // 1. Sample 256x256 HyperSwap RGBA (RGB = swapped face, A = built-in neural occlusion mask)
    float4 neuralSample = sampleCatmullRom256(neuralTex, patchUV);
    float neuralOccMask = smoothstep(0.06, 0.72, neuralSample.a);

    // 2. Tight Anatomical Face Mask: live 16-point jawline + brow polygon + border fade
    float hullMask;
    if (u.hasLiveHull != 0) {
        float sd = sdPolygon16(patchUV, hullPoints);
        float featherW = clamp(u.featherRadius * 0.50, 0.04, 0.13);
        hullMask = smoothstep(0.0, featherW, -sd);
    } else {
        float2 ellip = (patchUV - float2(0.50, 0.56)) / float2(0.34, 0.38);
        hullMask = 1.0 - smoothstep(0.72, 1.0, length(ellip));
    }

    float borderDist = min(min(patchUV.x, 1.0 - patchUV.x), min(patchUV.y, 1.0 - patchUV.y));
    float borderMask = smoothstep(0.03, 0.11, borderDist);
    float faceMask = neuralOccMask * hullMask * borderMask;
    if (faceMask <= 0.002) {
        return float4(0.0);
    }

    constexpr sampler sLinear(mag_filter::linear, min_filter::linear, address::clamp_to_edge);

    // 3. Thresholded Luminance Crispness on 256x256 (sharpens eyes/lashes/lips without skin noise)
    constexpr float step256 = 1.0 / 256.0;
    float3 blurNeural = (
        neuralTex.sample(sLinear, patchUV + float2(-step256, -step256)).rgb +
        neuralTex.sample(sLinear, patchUV + float2( step256, -step256)).rgb +
        neuralTex.sample(sLinear, patchUV + float2(-step256,  step256)).rgb +
        neuralTex.sample(sLinear, patchUV + float2( step256,  step256)).rgb
    ) * 0.25;
    float lumEdge = luminance(neuralSample.rgb) - luminance(blurNeural);
    float edgeMask = smoothstep(0.010, 0.040, abs(lumEdge));
    float3 rgb = clamp(neuralSample.rgb + lumEdge * edgeMask * u.sharpness, 0.0, 1.0);

    // 4. 5-Point Interior Skin-Tone & Directional Lighting Harmonization (zero specular flicker)
    if (u.colorMatchStrength > 0.01) {
        constexpr float2 samplePts[5] = {
            float2(0.36, 0.56), // left cheek
            float2(0.64, 0.56), // right cheek
            float2(0.50, 0.34), // forehead
            float2(0.50, 0.48), // nose bridge
            float2(0.50, 0.76)  // chin
        };

        float3 liveSum = float3(0.0);
        float3 neuSum  = float3(0.0);
        float3 liveLeft = float3(0.0);
        float3 liveRight = float3(0.0);
        float3 neuLeft = float3(0.0);
        float3 neuRight = float3(0.0);

        for (int i = 0; i < 5; ++i) {
            float2 pUV = samplePts[i];
            float2 cUV = clamp(float2(
                dot(u.invAffineRow0.xy, pUV) + u.invAffineRow0.z,
                dot(u.invAffineRow1.xy, pUV) + u.invAffineRow1.z
            ), 0.01, 0.99);
            float3 lc = cameraTex.sample(sLinear, cUV).rgb;
            float3 nc = neuralTex.sample(sLinear, pUV).rgb;
            liveSum += lc;
            neuSum  += nc;
            if (i == 0) { liveLeft = lc;  neuLeft = nc; }
            if (i == 1) { liveRight = lc; neuRight = nc; }
        }

        float3 globalRatio = clamp((liveSum * 0.2) / max(neuSum * 0.2, float3(0.08)), float3(0.72), float3(1.38));
        float3 leftRatio   = clamp(liveLeft  / max(neuLeft,  float3(0.08)), float3(0.76), float3(1.32));
        float3 rightRatio  = clamp(liveRight / max(neuRight, float3(0.08)), float3(0.76), float3(1.32));
        float lrBlend = smoothstep(0.30, 0.70, patchUV.x);
        float3 directionalRatio = mix(leftRatio, rightRatio, lrBlend);
        float3 toneRatio = mix(globalRatio, directionalRatio, 0.35);

        float harmonizeWeight = mix(u.colorMatchStrength * 0.45, min(0.92, u.colorMatchStrength + 0.35), 1.0 - faceMask);
        rgb = mix(rgb, clamp(rgb * toneRatio, 0.0, 1.0), harmonizeWeight);
    }

    // 5. Subtle Live Camera Sensor Micro-Grain Fusion so 256x256 neural skin matches native iPhone lens grain
    float2 camTexel = 1.0 / float2(max(cameraTex.get_width(), 1u), max(cameraTex.get_height(), 1u));
    float3 liveExact = cameraTex.sample(sLinear, camUV).rgb;
    float3 liveBlur = (
        cameraTex.sample(sLinear, camUV + float2(-camTexel.x * 1.5, 0.0)).rgb +
        cameraTex.sample(sLinear, camUV + float2( camTexel.x * 1.5, 0.0)).rgb +
        cameraTex.sample(sLinear, camUV + float2(0.0, -camTexel.y * 1.5)).rgb +
        cameraTex.sample(sLinear, camUV + float2(0.0,  camTexel.y * 1.5)).rgb
    ) * 0.25;
    float liveMicroGrain = clamp(luminance(liveExact) - luminance(liveBlur), -0.022, 0.022);
    rgb = clamp(rgb + liveMicroGrain * 0.28 * faceMask, 0.0, 1.0);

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
