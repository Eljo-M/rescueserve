#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace rescueserve {

// IEEE 754 binary16 (FP16) software conversions
uint16_t float_to_fp16(float value) noexcept;
float fp16_to_float(uint16_t bits) noexcept;

// FP8 E4M3fn (1 sign, 4 exponent, 3 mantissa, bias=7, max=448.0, no inf)
// Used for hardware-aligned KV-cache compression (2x over FP16).
uint8_t float_to_fp8_e4m3(float value) noexcept;
float fp8_e4m3_to_float(uint8_t bits) noexcept;

// Vectorized block quantization for FP8 E4M3 with per-group scaling
struct FP8QuantizedSpan {
    std::vector<uint8_t> data;
    std::vector<float> scales; // 1 scale per group_size elements
    uint32_t group_size = 32;
};

void quantize_fp8_e4m3(
    std::span<const float> src,
    std::span<uint8_t> dst_codes,
    std::span<float> dst_scales,
    uint32_t group_size) noexcept;

void dequantize_fp8_e4m3(
    std::span<const uint8_t> src_codes,
    std::span<const float> src_scales,
    std::span<float> dst,
    uint32_t group_size) noexcept;

// Asymmetric per-group INT4 quantization (packed 2 values per byte: low nibble = even, high nibble = odd)
// Achieves ~3.5x-3.8x compression over FP16 depending on group size (32 or 64).
void quantize_int4_asym(
    std::span<const float> src,
    std::span<uint8_t> dst_packed, // size = ceil(src.size() / 2)
    std::span<float> dst_scales,   // size = ceil(src.size() / group_size)
    std::span<float> dst_zeros,    // size = ceil(src.size() / group_size)
    uint32_t group_size) noexcept;

void dequantize_int4_asym(
    std::span<const uint8_t> src_packed,
    std::span<const float> src_scales,
    std::span<const float> src_zeros,
    std::span<float> dst,
    uint32_t group_size) noexcept;

// Fused dot products (avoiding full-buffer dequantization materialization)
float dot_f32_fp16(
    std::span<const float> query,
    std::span<const uint16_t> key_fp16) noexcept;

float dot_f32_fp8_e4m3(
    std::span<const float> query,
    std::span<const uint8_t> key_fp8,
    std::span<const float> scales,
    uint32_t group_size) noexcept;

float dot_f32_int4_asym(
    std::span<const float> query,
    std::span<const uint8_t> key_packed,
    std::span<const float> scales,
    std::span<const float> zeros,
    uint32_t group_size) noexcept;

// Fused axpy accumulation: out[i] += weight * dequant(val[i])
void axpy_fp16(
    float weight,
    std::span<const uint16_t> val_fp16,
    std::span<float> out) noexcept;

void axpy_fp8_e4m3(
    float weight,
    std::span<const uint8_t> val_fp8,
    std::span<const float> scales,
    uint32_t group_size,
    std::span<float> out) noexcept;

void axpy_int4_asym(
    float weight,
    std::span<const uint8_t> val_packed,
    std::span<const float> scales,
    std::span<const float> zeros,
    uint32_t group_size,
    std::span<float> out) noexcept;

// Fast F32 dot product (AVX2-accelerated when compiled with -mavx2 -mfma)
float dot_f32(std::span<const float> a, std::span<const float> b) noexcept;

} // namespace rescueserve
