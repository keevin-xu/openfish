//===- add_rmsnorm.cc - fused deepnorm residual + RMSNorm rows for AIE2P -===//
//
// openfish experiment add_rmsnorm_cc (H): per row of XY = [x | y] (x = residual stream, y = the sublayer's output),
//   k   = bf16(alpha * x + y)                       one rounding (mac into an f32 accumulator)
//   ss  = sum(k * k)                                squares exact in f32, accumulated per lane over the 16-lane chunks
//                                                   in order, then a lane tree 8, 4, 2, 1
//   rs  = bf16(invsqrt(ss * (1/N) + eps))           scalar f32
//   out = bf16(bf16(k * rs) * w)
// v2: rows in groups of 4 (interleaved chains), k scratch separate from the output, ss / N as an exponent subtract.
// This is the arithmetic of the DSL kernels it replaces (kernels/axpy + kernels/rmsnorm, and
// experimental/add_rmsnorm v3), read from their lowered LLVM IR (2026-12-25): bf16 conversions with rounding mode floor
// (control register 1 = 0), mac for the add, bf.mul for the squares, a 16-lane accumulate then vshift 32 / 16 / 8 / 4
// bytes, scalar fmul + fadd, llvm.aie2p.invsqrt, fptrunc to bf16, two bf.mul passes. Goal: bit-identical output.
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <stdint.h>

#ifndef DIM_N
#define DIM_N 512
#endif

#define ARMS_STR(a) #a
#define ARMS_LOOP_MIN(x) _Pragma(ARMS_STR(clang loop min_iteration_count(x)))
#define ARMS_UNROLL_FULL _Pragma("clang loop unroll(full)")

constexpr int V = 16;
constexpr int G = 4;  // rows per group: their dependency chains interleave
static_assert((DIM_N & (DIM_N - 1)) == 0 && DIM_N >= 2 * V, "DIM_N: a power of two");
constexpr unsigned LOG2_N = __builtin_ctz(DIM_N);
// k rows of the current group (separate from the output so the last pass reads and writes different buffers)
static bfloat16 kbuf[G * DIM_N] __attribute__((aligned(64)));

// ss * (1 / N), N = 2^LOG2_N: an exponent subtract when ss is normal and the result stays normal (exact, the same
// value the f32 multiply gives); otherwise the multiply itself (the DSL kernel's fmul, a library call here)
static inline float scale_inv_n(float ss) {
  const uint32_t b = __builtin_bit_cast(uint32_t, ss);
  const uint32_t e = (b >> 23) & 0xffu;
  if (e > LOG2_N && e != 0xffu) return __builtin_bit_cast(float, b - (LOG2_N << 23));
  return ss * (1.0f / DIM_N);
}

// lane 0 of (((t + t>>8) + >>4) + >>2) + >>1, then rs = bf16(invsqrt(ss / N + eps))
static inline bfloat16 rstd_of(const ::aie::accum<accfloat, V> &s) {
  ::aie::vector<float, V> t = s.template to_vector<float>();
  t = ::aie::add(t, ::aie::shuffle_down(t, 8));
  t = ::aie::add(t, ::aie::shuffle_down(t, 4));
  t = ::aie::add(t, ::aie::shuffle_down(t, 2));
  t = ::aie::add(t, ::aie::shuffle_down(t, 1));
  const float ms = scale_inv_n(t[0]);
  const float v = ms + 1e-5f;  // separate statement: no fused multiply-add
  const float r = ::aie::invsqrt(v);
  return (bfloat16)r;
}

// NR rows (1 or G): k = bf16(alpha * x + y) and its per-lane square sums in one pass, then out = bf16(bf16(k * rs) * w)
template <int NR>
static inline void rows(const bfloat16 *restrict xy, const bfloat16 *restrict w, bfloat16 *restrict out,
                        bfloat16 alpha) {
  ::aie::accum<accfloat, V> s[NR];
  ARMS_UNROLL_FULL
  for (int g = 0; g < NR; ++g) {  // first chunk: s = k0 * k0
    const bfloat16 *x = xy + g * 2 * DIM_N;
    ::aie::accum<accfloat, V> a;
    a.from_vector(::aie::load_v<V>(x + DIM_N));
    a = ::aie::mac(a, ::aie::load_v<V>(x), alpha);
    ::aie::vector<bfloat16, V> k = a.template to_vector<bfloat16>();
    ::aie::store_v(kbuf + g * DIM_N, k);
    s[g] = ::aie::mul(k, k);
  }
  ARMS_LOOP_MIN(DIM_N / V - 1)
  for (int i = V; i < DIM_N; i += V) {
    ARMS_UNROLL_FULL
    for (int g = 0; g < NR; ++g) {
      const bfloat16 *x = xy + g * 2 * DIM_N;
      ::aie::accum<accfloat, V> a;
      a.from_vector(::aie::load_v<V>(x + DIM_N + i));
      a = ::aie::mac(a, ::aie::load_v<V>(x + i), alpha);
      ::aie::vector<bfloat16, V> k = a.template to_vector<bfloat16>();
      ::aie::store_v(kbuf + g * DIM_N + i, k);
      ::aie::accum<accfloat, V> sq = ::aie::mul(k, k);
      s[g] = ::aie::add(s[g], sq.template to_vector<float>());
    }
  }
  bfloat16 rb[NR];
  ARMS_UNROLL_FULL
  for (int g = 0; g < NR; ++g) rb[g] = rstd_of(s[g]);
  ARMS_LOOP_MIN(DIM_N / V)
  for (int i = 0; i < DIM_N; i += V) {
    const ::aie::vector<bfloat16, V> wv = ::aie::load_v<V>(w + i);
    ARMS_UNROLL_FULL
    for (int g = 0; g < NR; ++g) {
      ::aie::vector<bfloat16, V> t1 =
          ::aie::mul(::aie::load_v<V>(kbuf + g * DIM_N + i), rb[g]).template to_vector<bfloat16>();
      ::aie::store_v(out + g * DIM_N + i, ::aie::mul(t1, wv).template to_vector<bfloat16>());
    }
  }
}

// openfish (I part 2, experimental/norm_pack): the 8 output rows `out` [8][N] also as packed bfp16ebs8 A blocks for
// the next GEMM: block k_b = rows 0..7 x columns 8 k_b .. 8 k_b + 7 (72 bytes: per row a shared exponent + 8
// mantissas), blocks k_b = 0..N/8-1 in order. The conversion is the GEMM's own (accfloat(bf16 block)
// .to_vector<bfp16ebs8>() under conv_even, as matmul_vectorized_2x2_bfp16_bf16_f32's `accA0 = A0`), so a GEMM reading
// these blocks multiplies the values it would have converted itself.
static inline void pack_rows8(const bfloat16 *restrict out, uint8_t *restrict pk) {
  ::aie::set_rounding(::aie::rounding_mode::conv_even);
  ::aie::block_vector_output_buffer_stream<bfp16ebs8, 64> os(reinterpret_cast<bfp16ebs8 *>(pk));
  ARMS_LOOP_MIN(DIM_N / 32)
  for (int c = 0; c < DIM_N; c += 32) {  // 4 blocks per pass: one 32-value load per row
    ::aie::vector<bfloat16, 32> rv[8];
    ARMS_UNROLL_FULL
    for (int r = 0; r < 8; ++r) rv[r] = ::aie::load_v<32>(out + r * DIM_N + c);
    ARMS_UNROLL_FULL
    for (int q = 0; q < 4; ++q) {
      ::aie::vector<bfloat16, 64> v;
      ARMS_UNROLL_FULL
      for (int r = 0; r < 8; ++r) v.insert(r, rv[r].template extract<8>(q));
      ::aie::accum<accfloat, 64> a;
      a = v;
      os.push(a.template to_vector<bfp16ebs8>());
    }
  }
  ::aie::set_rounding(::aie::rounding_mode::floor);
}

extern "C" {
// xy: nrows rows of [x (N) | y (N)]; w: N; out: nrows rows of N; alpha_bits: alpha as bf16 bits (low 16 bits)
void add_rmsnorm_rows(bfloat16 *xy, bfloat16 *w, bfloat16 *out, int32_t nrows, int32_t alpha_bits) {
  ::aie::set_rounding(::aie::rounding_mode::floor);
  const uint16_t ab = (uint16_t)alpha_bits;
  const bfloat16 alpha = __builtin_bit_cast(bfloat16, ab);
  int r = 0;
#ifdef OPENFISH_COPY_ONLY  // diagnosis: data movement only (out = x)
  for (; r < nrows; ++r)
    for (int i = 0; i < DIM_N; i += V) ::aie::store_v(out + r * DIM_N + i, ::aie::load_v<V>(xy + r * 2 * DIM_N + i));
#endif
  for (; r + G <= nrows; r += G) rows<G>(xy + r * 2 * DIM_N, w, out + r * DIM_N, alpha);
  for (; r < nrows; ++r) rows<1>(xy + r * 2 * DIM_N, w, out + r * DIM_N, alpha);
}

// openfish (I part 2): rows `part` * nrows .. of an 8-row output group (out [8][N]); the last part also packs all 8
// rows into pk (N / 8 blocks of 72 bytes, see pack_rows8). nrows * (part + 1) == 8 on the last part.
void add_rmsnorm_rows_pack(bfloat16 *xy, bfloat16 *w, bfloat16 *out, uint8_t *pk, int32_t nrows, int32_t alpha_bits,
                           int32_t part) {
  add_rmsnorm_rows(xy, w, out + part * nrows * DIM_N, nrows, alpha_bits);
  if ((part + 1) * nrows == 8) pack_rows8(out, pk);
}
}
