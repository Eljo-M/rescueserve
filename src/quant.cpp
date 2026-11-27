#include "rescueserve/quant.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace rescueserve {

namespace {

constexpr float kFP8E4M3Max = 448.0f;

// Build compile-time-like lookup table for FP8 E4M3fn -> FP32 (O(1) branchless decode)
std::array<float, 256> build_fp8_e4m3_lut() noexcept {
    std::array<float, 256> lut{};
    for (uint32_t i = 0; i < 256; ++i) {
        const uint32_t sign = (i >> 7) & 1u;
        const uint32_t exp = (i >> 3) & 0xFu;
        const uint32_t mant = i & 0x7u;
        float val = 0.0f;
        if (exp == 0) {
            // Subnormal: (-1)^s * 2^(-6) * (mant / 8)
            val = std::ldexp(static_cast<float>(mant) / 8.0f, -6);
        } else if (exp == 15 && mant == 7) {
            val = std::numeric_limits<float>::quiet_NaN();
        } else {
            // Normal: (-1)^s * 2^(exp - 7) * (1 + mant / 8)
            val = std::ldexp(1.0f + static_cast<float>(mant) / 8.0f, static_cast<int>(exp) - 7);
        }
        lut[i] = sign ? -val : val;
    }
    return lut;
}

const std::array<float, 256> kFP8E4M3LUT = build_fp8_e4m3_lut();

} // namespace

uint16_t float_to_fp16(float value) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;

    if (exp == 0xFFu) {
        // Inf or NaN
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }

    int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) {
        // Saturate to max finite FP16 (65504.0) to avoid Inf propagation in KV cache
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t shifted = (mant | 0x800000u) >> (14 - new_exp);
        return static_cast<uint16_t>(sign | shifted);
    }

    const uint32_t round_bit = (mant >> 12) & 1u;
    uint32_t h = sign | (static_cast<uint32_t>(new_exp) << 10) | (mant >> 13);
    h += round_bit;
    return static_cast<uint16_t>(h);
}

float fp16_to_float(uint16_t bits) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(bits & 0x8000u)) << 16;
    const uint32_t exp = (bits >> 10) & 0x1Fu;
    const uint32_t mant = bits & 0x03FFu;

    if (exp == 0) {
        if (mant == 0) {
            return std::bit_cast<float>(sign);
        }
        // Subnormal
        float val = std::ldexp(static_cast<float>(mant), -24);
        return (bits & 0x8000u) ? -val : val;
    }
    if (exp == 31) {
        const uint32_t f_bits = sign | 0x7F800000u | (mant << 13);
        return std::bit_cast<float>(f_bits);
    }
    const uint32_t f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
    return std::bit_cast<float>(f_bits);
}

uint8_t float_to_fp8_e4m3(float value) noexcept {
    if (std::isnan(value)) return 0x7Fu;
    const uint8_t sign = (value < 0.0f) ? 0x80u : 0x00u;
    float abs_v = std::fabs(value);
    if (abs_v == 0.0f) return sign;
    if (abs_v >= kFP8E4M3Max) {
        return static_cast<uint8_t>(sign | 0x7Eu); // Max finite E4M3fn = 448.0
    }

    int exp = 0;
    float frac = std::frexp(abs_v, &exp); // abs_v = frac * 2^exp, frac in [0.5, 1.0)
    // Convert to 1.xxx * 2^(exp - 1)
    int unbiased = exp - 1;
    int biased = unbiased + 7;

    if (biased <= 0) {
        // Subnormal: step = 2^(-9)
        int q = static_cast<int>(std::lround(abs_v * 512.0f));
        q = std::clamp(q, 0, 7);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
    }

    // Normal: mantissa in [0, 7]
    float m_scaled = (frac * 2.0f - 1.0f) * 8.0f;
    int mant = static_cast<int>(std::lround(m_scaled));
    if (mant >= 8) {
        mant = 0;
        biased += 1;
    }
    if (biased >= 15) {
        // Clamp to 0x7E (exp=15, mant=6 => 448.0) since (15,7) is NaN
        biased = 15;
        mant = std::min(mant, 6);
    }
    return static_cast<uint8_t>(sign | (static_cast<uint8_t>(biased) << 3) | static_cast<uint8_t>(mant));
}

float fp8_e4m3_to_float(uint8_t bits) noexcept {
    return kFP8E4M3LUT[bits];
}

void quantize_fp8_e4m3(
    std::span<const float> src,
    std::span<uint8_t> dst_codes,
    std::span<float> dst_scales,
    uint32_t group_size) noexcept {
    const size_t n = src.size();
    const size_t num_groups = (n + group_size - 1) / group_size;
    for (size_t g = 0; g < num_groups; ++g) {
        const size_t start = g * group_size;
        const size_t end = std::min(start + group_size, n);
        float max_abs = 0.0f;
        for (size_t i = start; i < end; ++i) {
            max_abs = std::max(max_abs, std::fabs(src[i]));
        }
        const float scale = (max_abs > 1e-12f) ? (max_abs / kFP8E4M3Max) : 1.0f;
        const float inv_scale = 1.0f / scale;
        dst_scales[g] = scale;
        for (size_t i = start; i < end; ++i) {
            dst_codes[i] = float_to_fp8_e4m3(src[i] * inv_scale);
        }
    }
}

void dequantize_fp8_e4m3(
    std::span<const uint8_t> src_codes,
    std::span<const float> src_scales,
    std::span<float> dst,
    uint32_t group_size) noexcept {
    const size_t n = dst.size();
    const size_t num_groups = (n + group_size - 1) / group_size;
    for (size_t g = 0; g < num_groups; ++g) {
        const size_t start = g * group_size;
        const size_t end = std::min(start + group_size, n);
        const float scale = src_scales[g];
        for (size_t i = start; i < end; ++i) {
            dst[i] = kFP8E4M3LUT[src_codes[i]] * scale;
        }
    }
}

void quantize_int4_asym(
    std::span<const float> src,
    std::span<uint8_t> dst_packed,
    std::span<float> dst_scales,
    std::span<float> dst_zeros,
    uint32_t group_size) noexcept {
    const size_t n = src.size();
    const size_t num_groups = (n + group_size - 1) / group_size;
    std::fill(dst_packed.begin(), dst_packed.end(), uint8_t{0});

    for (size_t g = 0; g < num_groups; ++g) {
        const size_t start = g * group_size;
        const size_t end = std::min(start + group_size, n);
        float min_v = src[start];
        float max_v = src[start];
        for (size_t i = start + 1; i < end; ++i) {
            min_v = std::min(min_v, src[i]);
            max_v = std::max(max_v, src[i]);
        }
        const float range = max_v - min_v;
        const float scale = (range > 1e-12f) ? (range / 15.0f) : 1.0f;
        const float inv_scale = (range > 1e-12f) ? (15.0f / range) : 0.0f;
        dst_scales[g] = scale;
        dst_zeros[g] = min_v;

        for (size_t i = start; i < end; ++i) {
            int q = static_cast<int>(std::lround((src[i] - min_v) * inv_scale));
            q = std::clamp(q, 0, 15);
            const size_t byte_idx = i >> 1;
            if ((i & 1u) == 0u) {
                dst_packed[byte_idx] |= static_cast<uint8_t>(q & 0x0Fu);
            } else {
                dst_packed[byte_idx] |= static_cast<uint8_t>((q & 0x0Fu) << 4);
            }
        }
    }
}

void dequantize_int4_asym(
    std::span<const uint8_t> src_packed,
    std::span<const float> src_scales,
    std::span<const float> src_zeros,
    std::span<float> dst,
    uint32_t group_size) noexcept {
    const size_t n = dst.size();
    const size_t num_groups = (n + group_size - 1) / group_size;
    for (size_t g = 0; g < num_groups; ++g) {
        const size_t start = g * group_size;
        const size_t end = std::min(start + group_size, n);
        const float scale = src_scales[g];
        const float zero = src_zeros[g];
        for (size_t i = start; i < end; ++i) {
            const uint8_t byte = src_packed[i >> 1];
            const uint8_t q = (i & 1u) ? (byte >> 4) : (byte & 0x0Fu);
            dst[i] = zero + static_cast<float>(q) * scale;
        }
    }
}

float dot_f32_fp16(
    std::span<const float> query,
    std::span<const uint16_t> key_fp16) noexcept {
    float acc = 0.0f;
    const size_t n = query.size();
    for (size_t i = 0; i < n; ++i) {
        acc += query[i] * fp16_to_float(key_fp16[i]);
    }
    return acc;
}

float dot_f32_fp8_e4m3(
    std::span<const float> query,
    std::span<const uint8_t> key_fp8,
    std::span<const float> scales,
    uint32_t group_size) noexcept {
    float total = 0.0f;
    const size_t n = query.size();
    const size_t num_groups = (n + group_size - 1) / group_size;
    for (size_t g = 0; g < num_groups; ++g) {
        const size_t start = g * group_size;
        const size_t end = std::min(start + group_size, n);
        float group_acc = 0.0f;
        for (size_t i = start; i < end; ++i) {
            group_acc += query[i] * kFP8E4M3LUT[key_fp8[i]];
        }
        total += group_acc * scales[g];
    }
    return total;
}

float dot_f32_int4_asym(
    std::span<const float> query,
    std::span<const uint8_t> key_packed,
    std::span<const float> scales,
    std::span<const float> zeros,
    uint32_t group_size) noexcept {
    float total = 0.0f;
    const size_t n = query.size();
    const size_t num_groups = (n + group_size - 1) / group_size;
    for (size_t g = 0; g < num_groups; ++g) {
        const size_t start = g * group_size;
        const size_t end = std::min(start + group_size, n);
        float q_sum = 0.0f;
        float qk_sum = 0.0f;
        for (size_t i = start; i < end; ++i) {
            const uint8_t byte = key_packed[i >> 1];
            const uint8_t q = (i & 1u) ? (byte >> 4) : (byte & 0x0Fu);
            const float qi = query[i];
            q_sum += qi;
            qk_sum += qi * static_cast<float>(q);
        }
        // dot(q, zero + scale * k_q) = zero * sum(q) + scale * dot(q, k_q)
        total += zeros[g] * q_sum + scales[g] * qk_sum;
    }
    return total;
}

void axpy_fp16(
    float weight,
    std::span<const uint16_t> val_fp16,
    std::span<float> out) noexcept {
    const size_t n = out.size();
    for (size_t i = 0; i < n; ++i) {
        out[i] += weight * fp16_to_float(val_fp16[i]);
    }
}

void axpy_fp8_e4m3(
    float weight,
    std::span<const uint8_t> val_fp8,
    std::span<const float> scales,
    uint32_t group_size,
    std::span<float> out) noexcept {
    const size_t n = out.size();
    const size_t num_groups = (n + group_size - 1) / group_size;
    for (size_t g = 0; g < num_groups; ++g) {
        const size_t start = g * group_size;
        const size_t end = std::min(start + group_size, n);
        const float ws = weight * scales[g];
        for (size_t i = start; i < end; ++i) {
            out[i] += ws * kFP8E4M3LUT[val_fp8[i]];
        }
    }
}

void axpy_int4_asym(
    float weight,
    std::span<const uint8_t> val_packed,
    std::span<const float> scales,
    std::span<const float> zeros,
    uint32_t group_size,
    std::span<float> out) noexcept {
    const size_t n = out.size();
    const size_t num_groups = (n + group_size - 1) / group_size;
    for (size_t g = 0; g < num_groups; ++g) {
        const size_t start = g * group_size;
        const size_t end = std::min(start + group_size, n);
        const float ws = weight * scales[g];
        const float wz = weight * zeros[g];
        for (size_t i = start; i < end; ++i) {
            const uint8_t byte = val_packed[i >> 1];
            const uint8_t q = (i & 1u) ? (byte >> 4) : (byte & 0x0Fu);
            out[i] += wz + ws * static_cast<float>(q);
        }
    }
}

float dot_f32(std::span<const float> a, std::span<const float> b) noexcept {
    const size_t n = a.size();
    size_t i = 0;
    float acc = 0.0f;

#if defined(__AVX2__) && defined(__FMA__)
    __m256 vsum = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a.data() + i);
        __m256 vb = _mm256_loadu_ps(b.data() + i);
        vsum = _mm256_fmadd_ps(va, vb, vsum);
    }
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, vsum);
    acc = (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]) + (tmp[4] + tmp[5]) + (tmp[6] + tmp[7]);
#endif

    for (; i < n; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

} // namespace rescueserve
