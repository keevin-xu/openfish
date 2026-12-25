//===- add_rmsnorm.cc - fused deepnorm residual + RMSNorm rows for AIE2P -===//
//
// openfish experiment add_rmsnorm_cc (H): per row of XY = [x | y] (x = residual stream, y = the sublayer's output),
//   k   = bf16(alpha * x + y)                       one rounding (mac into an f32 accumulator)
//   ss  = sum(k * k)                                squares exact in f32, accumulated per lane over the 16-lane chunks
//                                                   in order, then a lane tree 8, 4, 2, 1
//   rs  = bf16(invsqrt(ss * (1/N) + eps))           scalar f32
//   out = bf16(bf16(k * rs) * w)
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

template <int N>
static inline void add_rmsnorm_row(const bfloat16 *restrict x, const bfloat16 *restrict y, const bfloat16 *restrict w,
                                   bfloat16 *restrict o, bfloat16 alpha) {
  constexpr int V = 16;
  // k = bf16(alpha * x + y), written into the output row (scratch until the last pass)
  for (int i = 0; i < N; i += V) {
    ::aie::accum<accfloat, V> a;
    a.from_vector(::aie::load_v<V>(y + i));
    a = ::aie::mac(a, ::aie::load_v<V>(x + i), alpha);
    ::aie::store_v(o + i, a.template to_vector<bfloat16>());
  }
  // per-lane sum of exact squares, chunks in order
  ::aie::vector<bfloat16, V> k0 = ::aie::load_v<V>(o);
  ::aie::accum<accfloat, V> s = ::aie::mul(k0, k0);
  for (int i = V; i < N; i += V) {
    ::aie::vector<bfloat16, V> kv = ::aie::load_v<V>(o + i);
    ::aie::accum<accfloat, V> sq = ::aie::mul(kv, kv);
    s = ::aie::add(s, sq.template to_vector<float>());
  }
  // lane tree: lane 0 += lane 8, then 4, 2, 1
  ::aie::vector<float, V> t = s.template to_vector<float>();
  t = ::aie::add(t, ::aie::shuffle_down(t, 8));
  t = ::aie::add(t, ::aie::shuffle_down(t, 4));
  t = ::aie::add(t, ::aie::shuffle_down(t, 2));
  t = ::aie::add(t, ::aie::shuffle_down(t, 1));
  const float ss = t[0];
  // separate statements: no fused multiply-add (the DSL kernel does fmul then fadd)
  const float ms = ss * (1.0f / N);
  const float v = ms + 1e-5f;
  const float r = ::aie::invsqrt(v);
  const bfloat16 rb = (bfloat16)r;
  // out = bf16(bf16(k * rs) * w)
  for (int i = 0; i < N; i += V) {
    ::aie::vector<bfloat16, V> kv = ::aie::load_v<V>(o + i);
    ::aie::vector<bfloat16, V> t1 = ::aie::mul(kv, rb).template to_vector<bfloat16>();
    ::aie::vector<bfloat16, V> t2 = ::aie::mul(t1, ::aie::load_v<V>(w + i)).template to_vector<bfloat16>();
    ::aie::store_v(o + i, t2);
  }
}

extern "C" {
// xy: nrows rows of [x (N) | y (N)]; w: N; out: nrows rows of N; alpha_bits: alpha as bf16 bits (low 16 bits)
void add_rmsnorm_rows(bfloat16 *xy, bfloat16 *w, bfloat16 *out, int32_t nrows, int32_t alpha_bits) {
  ::aie::set_rounding(::aie::rounding_mode::floor);
  const uint16_t ab = (uint16_t)alpha_bits;
  const bfloat16 alpha = __builtin_bit_cast(bfloat16, ab);
  for (int r = 0; r < nrows; ++r) {
#ifdef OPENFISH_COPY_ONLY  // diagnosis: data movement only (out = x)
    for (int i = 0; i < DIM_N; i += 16) ::aie::store_v(out + r * DIM_N + i, ::aie::load_v<16>(xy + r * 2 * DIM_N + i));
    continue;
#endif
    add_rmsnorm_row<DIM_N>(xy + r * 2 * DIM_N, xy + r * 2 * DIM_N + DIM_N, w, out + r * DIM_N, alpha);
  }
}
}
