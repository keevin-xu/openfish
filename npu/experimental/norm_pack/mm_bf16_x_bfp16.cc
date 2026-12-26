//===- mm_bf16_x_bfp16.cc - bf16 A x bfp16ebs8 B -> bf16 C kernel ---------===//
//
// Copyright (C) 2026, Advanced Micro Devices, Inc.
// SPDX-License-Identifier: MIT
//
// Mixed-precision GEMM micro-kernel: bf16 activations × bfp16ebs8 weights,
// f32 L1 accumulator, bf16 store-out. Targets AIE2P `mac_8x8_8x8T` BFP MMUL.
// B is uint8 at the AIR boundary (no MLIR bfp16ebs8 element type) and the
// kernel reinterprets via `aie::block_vector<bfp16ebs8>`.
//
//===----------------------------------------------------------------------===//

#include <aie_api/aie.hpp>
#include <stdint.h>

#include "../../kernels/common/ktrace.h"  // openfish: microkernel-profiler markers (no-ops by default)

#ifndef DIM_M
#define DIM_M 64
#endif
#ifndef DIM_K
#define DIM_K 64
#endif
#ifndef DIM_N
#define DIM_N 64
#endif

constexpr aie::rounding_mode round_mode = aie::rounding_mode::conv_even;

// C is N-outer M-inner [n_b][m_b][r][t] (instead of the more natural M-outer)
// so the L1->L2 drain DMA fits in the AIE2P 3-dim BD step limit.
template <unsigned rowA, unsigned colA, unsigned colB, unsigned r, unsigned s,
          unsigned t>
static void matmul_vectorized_2x2_bfp16_bf16_f32(const bfloat16 *__restrict pA,
                                                 const bfp16ebs8 *__restrict pB,
                                                 float *__restrict pC) {
  const unsigned sizeA = r * s;
  const unsigned sizeB = s * t;
  const unsigned sizeC = r * t;

  for (unsigned j = 0; j < colB; j += 2) {
    float *__restrict pC1 = pC + (j * rowA) * sizeC;
    float *__restrict pC2 = pC + ((j + 1) * rowA) * sizeC;

    for (unsigned z = 0; z < rowA; z += 2) {
      const bfloat16 *__restrict pA1 = pA + (z * colA) * sizeA;
      const bfloat16 *__restrict pA2 = pA + ((z + 1) * colA) * sizeA;

      aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pB1bfp16(pB);
      aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pB2bfp16(pB);
      pB1bfp16.seek(j * colA);
      pB2bfp16.seek((j + 1) * colA);

      aie::vector<bfloat16, sizeA> A0;
      aie::vector<bfloat16, sizeA> A1;
      aie::block_vector<bfp16ebs8, sizeB> B0;
      aie::block_vector<bfp16ebs8, sizeB> B1;

      aie::accum<accfloat, sizeC> accC00(aie::load_v<sizeC>(pC1));
      aie::accum<accfloat, sizeC> accC10(aie::load_v<sizeC>(pC1 + sizeC));
      aie::accum<accfloat, sizeC> accC01(aie::load_v<sizeC>(pC2));
      aie::accum<accfloat, sizeC> accC11(aie::load_v<sizeC>(pC2 + sizeC));

      aie::accum<accfloat, 64> accA0;
      aie::accum<accfloat, 64> accA1;

      // Indexed loads avoid VLD_x_pstm_nrm_imm_pseudo Peano backend bug at
      // small tiles; no perf impact at larger tiles.
      KTRACE_BEGIN(MM_KLOOP);
      for (unsigned i = 0; i < colA; ++i) {
        A0 = aie::load_v<sizeA>(pA1 + i * sizeA);
        A1 = aie::load_v<sizeA>(pA2 + i * sizeA);

        accA0 = A0;
        accA1 = mul_elem_64(A1, concat(broadcast_one_to_v32bfloat16(),
                                       broadcast_one_to_v32bfloat16()));

        B0 = pB1bfp16.pop();
        B1 = pB2bfp16.pop();

        accC00 = mac_8x8_8x8T(accA0.to_vector<bfp16ebs8>(), B0, accC00);
        accC01 = mac_8x8_8x8T(accA0.to_vector<bfp16ebs8>(), B1, accC01);
        accC10 = mac_8x8_8x8T(accA1.to_vector<bfp16ebs8>(), B0, accC10);
        accC11 = mac_8x8_8x8T(accA1.to_vector<bfp16ebs8>(), B1, accC11);
      }
      KTRACE_END(MM_KLOOP);

      aie::store_v(pC1, accC00.template to_vector<float>());
      aie::store_v(pC1 + sizeC, accC10.template to_vector<float>());
      pC1 += 2 * sizeC;
      aie::store_v(pC2, accC01.template to_vector<float>());
      aie::store_v(pC2 + sizeC, accC11.template to_vector<float>());
      pC2 += 2 * sizeC;
    }
  }
}

template <unsigned m_tile, unsigned n_tile>
static void zero_mn_f32_impl(float *__restrict c) {
  constexpr unsigned VW = 16;
  constexpr unsigned NTOT = m_tile * n_tile;
  static_assert(NTOT % VW == 0,
                "m_tile*n_tile must be a multiple of f32 vector width");
  aie::vector<float, VW> zv = aie::zeros<float, VW>();
  for (unsigned i = 0; i < NTOT; i += VW)
    aie::store_v(c + i, zv);
}

template <unsigned m_tile, unsigned n_tile>
static void f32_to_bf16_mn_impl(const float *__restrict src,
                                bfloat16 *__restrict dst) {
  constexpr unsigned VW = 16;
  constexpr unsigned NTOT = m_tile * n_tile;
  static_assert(NTOT % VW == 0, "m_tile*n_tile must be a multiple of VW");
  // openfish (promoted 2026-12-24 from experimental/gemm_bfp16w_vconv): one vector conversion for 16 values instead of mlir-air's per-value
  // loop (vb[j] = (bfloat16)v[j]), which Peano compiles to an extract + whole-register vconv + insert per value
  // (~6 cycles per value, 54% of fc1's core cycles; npu/ktrace/README.md). Same vconv.bf16.fp32, same rounding mode.
  for (unsigned i = 0; i < NTOT; i += VW) {
    aie::accum<accfloat, VW> acc;
    acc.from_vector(aie::load_v<VW>(src + i));
    aie::store_v(dst + i, acc.template to_vector<bfloat16>());
  }
}

#ifdef OPENFISH_A_BFP16
// openfish (I, R58; from experimental/gemm_bfp16w_pa): A arrives packed (bfp16ebs8 blocks [m_b][k_b], 72 bytes each, written by
// fc1's f32_silu_mul_to_bfp16_mn with this kernel's own conversion), so the K loop pops A blocks instead of converting
// bf16 ones. The mmuls and their order are matmul_vectorized_2x2_bfp16_bf16_f32's.
// Both operands in pair order so the K loop runs on two block streams (AIE2P has two stream-state registers; four
// streams spill them every step): A [z / 2][k_b][z % 2], B [j / 2][k_b][j % 2] (the host packs B this way for this
// kernel: manifest b_layout "pairs").
template <unsigned rowA, unsigned colA, unsigned colB, unsigned r, unsigned s, unsigned t>
static void matmul_vectorized_2x2_bfp16_bfp16_f32(const bfp16ebs8 *__restrict pA, const bfp16ebs8 *__restrict pB,
                                                  float *__restrict pC) {
  const unsigned sizeB = s * t;
  const unsigned sizeC = r * t;
  for (unsigned j = 0; j < colB; j += 2) {
    float *__restrict pC1 = pC + (j * rowA) * sizeC;
    float *__restrict pC2 = pC + ((j + 1) * rowA) * sizeC;
    for (unsigned z = 0; z < rowA; z += 2) {
      aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pAs(pA);
      pAs.seek(z * colA);  // pair z / 2 starts at block (z / 2) * colA * 2
      aie::block_vector_input_buffer_stream<bfp16ebs8, 64> pBs(pB);
      pBs.seek(j * colA);
      aie::accum<accfloat, sizeC> accC00(aie::load_v<sizeC>(pC1));
      aie::accum<accfloat, sizeC> accC10(aie::load_v<sizeC>(pC1 + sizeC));
      aie::accum<accfloat, sizeC> accC01(aie::load_v<sizeC>(pC2));
      aie::accum<accfloat, sizeC> accC11(aie::load_v<sizeC>(pC2 + sizeC));
      KTRACE_BEGIN(MM_KLOOP);
      for (unsigned i = 0; i < colA; ++i) {
        aie::block_vector<bfp16ebs8, 64> A0 = pAs.pop();
        aie::block_vector<bfp16ebs8, 64> A1 = pAs.pop();
        aie::block_vector<bfp16ebs8, sizeB> B0 = pBs.pop();
        aie::block_vector<bfp16ebs8, sizeB> B1 = pBs.pop();
        accC00 = mac_8x8_8x8T(A0, B0, accC00);
        accC01 = mac_8x8_8x8T(A0, B1, accC01);
        accC10 = mac_8x8_8x8T(A1, B0, accC10);
        accC11 = mac_8x8_8x8T(A1, B1, accC11);
      }
      KTRACE_END(MM_KLOOP);
      aie::store_v(pC1, accC00.template to_vector<float>());
      aie::store_v(pC1 + sizeC, accC10.template to_vector<float>());
      pC1 += 2 * sizeC;
      aie::store_v(pC2, accC01.template to_vector<float>());
      aie::store_v(pC2 + sizeC, accC11.template to_vector<float>());
      pC2 += 2 * sizeC;
    }
  }
}
#endif // OPENFISH_A_BFP16 (template)

extern "C" {

void matmul_bf16_x_bfp16_packed_f32(bfloat16 *pA, uint8_t *pB_bytes,
                                    float *pC) {
  constexpr int r = 8, s = 8, t = 8;
  constexpr int m = DIM_M, k = DIM_K, n = DIM_N;
  static_assert(m % (2 * r) == 0, "DIM_M must be multiple of 16 (2x mmul m)");
  static_assert(n % (2 * t) == 0, "DIM_N must be multiple of 16 (2x mmul n)");
  static_assert(k % s == 0, "DIM_K must be multiple of 8 (mmul k)");
  KTRACE_BEGIN(MATMUL);
  ::aie::set_rounding(round_mode);
  const bfp16ebs8 *pB = reinterpret_cast<const bfp16ebs8 *>(pB_bytes);
  matmul_vectorized_2x2_bfp16_bf16_f32<m / r, k / s, n / t, r, s, t>(pA, pB,
                                                                     pC);
  KTRACE_END(MATMUL);
}

void zero_vectorized_f32_mn(float *pC) {
  KTRACE_BEGIN(ZERO);
  zero_mn_f32_impl<DIM_M, DIM_N>(pC);
  KTRACE_END(ZERO);
}

#ifdef OPENFISH_A_BFP16
void matmul_bfp16_x_bfp16_packed_f32(uint8_t *pA_bytes, uint8_t *pB_bytes, float *pC) {
  constexpr int r = 8, s = 8, t = 8;
  constexpr int m = DIM_M, k = DIM_K, n = DIM_N;
  KTRACE_BEGIN(MATMUL);
  ::aie::set_rounding(round_mode);
  matmul_vectorized_2x2_bfp16_bfp16_f32<m / r, k / s, n / t, r, s, t>(reinterpret_cast<const bfp16ebs8 *>(pA_bytes),
                                                                      reinterpret_cast<const bfp16ebs8 *>(pB_bytes), pC);
  KTRACE_END(MATMUL);
}
#endif // OPENFISH_A_BFP16
#ifdef OPENFISH_EPILOGUE_SILU_MUL
// openfish: fc1 + silu_mul epilogue (from experimental/gemm_bfp16w_silu, promoted 2026-12-24). Compiled only with
// -DOPENFISH_EPILOGUE_SILU_MUL (build_artifact.py --epilogue silu_mul), so the plain kernel's object is unchanged. The host interleaves fc1's weight rows so that each
// DIM_N-wide output tile is [y (DIM_N/2 columns) | the matching gate (DIM_N/2)]; the accumulator layout is
// [n_b][m_b][r][t] (column blocks outermost), so y is the first half of the tile in memory and gate the second.
// out = silu(gate) * y, DIM_N/2 columns, computed with the same steps as the separate path:
//   1. fp32 -> bf16 for y and gate under conv_even (= f32_to_bf16_mn, the fc1 kernel's output today);
//   2. kernels/silu_mul/silu_and_mul.cc's bf16 math, under the rounding mode that kernel runs with (SILU_ROUNDING).
#ifndef SILU_ROUNDING
#define SILU_ROUNDING aie::rounding_mode::floor
#endif
void f32_silu_mul_to_bf16_mn(float *src, bfloat16 *dst) {
  KTRACE_BEGIN(OUT_CONVERT);
  constexpr unsigned VW = 16;
  constexpr unsigned HALF = DIM_M * DIM_N / 2;
  static_assert((DIM_N / 2) % 8 == 0 && HALF % VW == 0, "DIM_N/2 must be whole 8-column blocks");
  // 1. y -> dst (bf16); gate -> bf16 in place over the gate half of src (each write lands behind its read)
  ::aie::set_rounding(round_mode);
  bfloat16 *__restrict gb = reinterpret_cast<bfloat16 *>(src + HALF);
  for (unsigned i = 0; i < HALF; i += VW) {
    aie::accum<accfloat, VW> a;
    a.from_vector(aie::load_v<VW>(src + i));
    aie::store_v(dst + i, a.template to_vector<bfloat16>());
  }
  for (unsigned i = 0; i < HALF; i += VW) {
    aie::accum<accfloat, VW> a;
    a.from_vector(aie::load_v<VW>(src + HALF + i));
    aie::store_v(gb + i, a.template to_vector<bfloat16>());
  }
  // 2. silu_and_mul_bf16 (kernels/silu_mul/silu_and_mul.cc), gate = gb, up = y = dst, in place into dst
  ::aie::set_rounding(SILU_ROUNDING);
  aie::vector<bfloat16, VW> half_vec = aie::broadcast<bfloat16, VW>((bfloat16)0.5f);
  aie::vector<bfloat16, VW> one_vec = aie::broadcast<bfloat16, VW>((bfloat16)1.0f);
  for (unsigned i = 0; i < HALF; i += VW) {
    aie::vector<bfloat16, VW> g = aie::load_v<VW>(gb + i);
    aie::vector<bfloat16, VW> u = aie::load_v<VW>(dst + i);
    aie::vector<bfloat16, VW> g_half = aie::mul(g, half_vec);
    aie::accum<accfloat, VW> tanh_in;
    tanh_in.from_vector(g_half);
    aie::vector<bfloat16, VW> tanh_val = aie::tanh<bfloat16>(tanh_in.to_vector<float>());
    aie::vector<bfloat16, VW> one_plus_tanh = aie::add(one_vec, tanh_val);
    aie::vector<bfloat16, VW> sigmoid = aie::mul(half_vec, one_plus_tanh);
    aie::vector<bfloat16, VW> silu = aie::mul(g, sigmoid);
    aie::vector<bfloat16, VW> result = aie::mul(silu, u);
    aie::store_v(dst + i, result);
  }
  KTRACE_END(OUT_CONVERT);
}
#ifdef OPENFISH_OUT_BFP16
// openfish (I, R58; from experimental/gemm_bfp16w_pa): fc1's silu output packed as fc2's bfp16ebs8 A tiles. The bf16 values are
// f32_silu_mul_to_bf16_mn's (same steps); then each 8x8 block [r][t] (rows x output columns) goes through fc2's own A
// conversion (accfloat(block).to_vector<bfp16ebs8>() under conv_even: one shared exponent per row of 8 columns) and is
// written as dst = [m_b / 2][n_b (DIM_N/2/8)][m_b % 2][72 bytes], the order of fc2's paired L1 A tile
// [m_b / 2][k_b][2] once the memtile places this core's 4 column blocks at k_b = ty * 4 + n_b.
void f32_silu_mul_to_bfp16_mn(float *src, uint8_t *dst) {
  KTRACE_BEGIN(OUT_CONVERT);
  constexpr unsigned VW = 16;
  constexpr unsigned HALF = DIM_M * DIM_N / 2, MB = DIM_M / 8, NBH = DIM_N / 2 / 8;
  static_assert((DIM_N / 2) % 8 == 0 && HALF % VW == 0, "DIM_N/2 must be whole 8-column blocks");
  // 1. y -> bf16 in place over the y half of src, gate -> bf16 in place over the gate half (writes land behind reads)
  ::aie::set_rounding(round_mode);
  bfloat16 *__restrict yb = reinterpret_cast<bfloat16 *>(src);
  bfloat16 *__restrict gb = reinterpret_cast<bfloat16 *>(src + HALF);
  for (unsigned i = 0; i < HALF; i += VW) {
    aie::accum<accfloat, VW> a;
    a.from_vector(aie::load_v<VW>(src + i));
    aie::store_v(yb + i, a.template to_vector<bfloat16>());
  }
  for (unsigned i = 0; i < HALF; i += VW) {
    aie::accum<accfloat, VW> a;
    a.from_vector(aie::load_v<VW>(src + HALF + i));
    aie::store_v(gb + i, a.template to_vector<bfloat16>());
  }
  // 2. silu_and_mul_bf16, as f32_silu_mul_to_bf16_mn, in place into yb
  ::aie::set_rounding(SILU_ROUNDING);
  aie::vector<bfloat16, VW> half_vec = aie::broadcast<bfloat16, VW>((bfloat16)0.5f);
  aie::vector<bfloat16, VW> one_vec = aie::broadcast<bfloat16, VW>((bfloat16)1.0f);
  for (unsigned i = 0; i < HALF; i += VW) {
    aie::vector<bfloat16, VW> g = aie::load_v<VW>(gb + i);
    aie::vector<bfloat16, VW> u = aie::load_v<VW>(yb + i);
    aie::vector<bfloat16, VW> g_half = aie::mul(g, half_vec);
    aie::accum<accfloat, VW> tanh_in;
    tanh_in.from_vector(g_half);
    aie::vector<bfloat16, VW> tanh_val = aie::tanh<bfloat16>(tanh_in.to_vector<float>());
    aie::vector<bfloat16, VW> one_plus_tanh = aie::add(one_vec, tanh_val);
    aie::vector<bfloat16, VW> sigmoid = aie::mul(half_vec, one_plus_tanh);
    aie::vector<bfloat16, VW> silu = aie::mul(g, sigmoid);
    aie::vector<bfloat16, VW> result = aie::mul(silu, u);
    aie::store_v(yb + i, result);
  }
  // 3. fc2's A conversion, blocks re-ordered [m-block pair][n_b][2] (the packed fc2 kernel reads rows z, z + 1 of a
  // K step from one stream). yb's block (n_b, m_b) sits at (n_b * MB + m_b) * 64.
  ::aie::set_rounding(round_mode);
  aie::block_vector_output_buffer_stream<bfp16ebs8, 64> out(reinterpret_cast<bfp16ebs8 *>(dst));
  for (unsigned mp = 0; mp < MB / 2; ++mp) {
    for (unsigned nb = 0; nb < NBH; ++nb) {
     for (unsigned h = 0; h < 2; ++h) {
      const unsigned mb = 2 * mp + h;
      aie::vector<bfloat16, 64> v = aie::load_v<64>(yb + (nb * MB + mb) * 64);
      aie::accum<accfloat, 64> a;
      a = v;  // as fc2's `accA0 = A0`
      out.push(a.template to_vector<bfp16ebs8>());
     }
    }
  }
  KTRACE_END(OUT_CONVERT);
}
#endif // OPENFISH_OUT_BFP16
#endif // OPENFISH_EPILOGUE_SILU_MUL

#ifdef OPENFISH_EPILOGUE_ROPE_A
// openfish: wqkv + rope with the rope table carried in A (promoted 2026-12-24 from experimental/gemm_bfp16w_ropea).
// A' = [x | table row] (K + DIM_K columns), B' = the weights + one extra K chunk of zero mantissas whose bfp16 shared
// exponent bytes are a marker: ROPEA_MARK_ROT (q / k column tiles) or ROPEA_MARK_PLAIN (v). Real weights never pack
// to those exponents (a block's exponent is its largest element's; all-zero blocks pack to 0). In the marked K step
// the A tile is this core's table tile: no multiply (the accumulator is untouched, so the sum is the default one),
// copy it to `lut` and set `flag`; the drain then rotates (flag 1) or only converts (flag 0).
#define ROPEA_MARK_ROT 1
#define ROPEA_MARK_PLAIN 2
#define ROPEA_MARK_SKIP 3  // a padding K step (keeps the K-step count even: an odd count makes the L1 ping-pong
                           // allocate a third A / B tile, which does not fit L1)
#ifndef ROPE_ROUNDING
#define ROPE_ROUNDING aie::rounding_mode::floor
#endif
void matmul_bf16_x_bfp16_lut_f32(bfloat16 *pA, uint8_t *pB_bytes, float *pC, bfloat16 *lut, int32_t *flag) {
  const uint8_t e0 = pB_bytes[0];
  if (e0 == ROPEA_MARK_SKIP && pB_bytes[9] == e0) return;
  if ((e0 == ROPEA_MARK_ROT || e0 == ROPEA_MARK_PLAIN) && pB_bytes[9] == e0) {
    if (e0 == ROPEA_MARK_ROT) {
      for (unsigned i = 0; i < DIM_M * DIM_K; i += 32)
        aie::store_v(lut + i, aie::load_v<32>(pA + i));
    }
    flag[0] = e0 == ROPEA_MARK_ROT;
    return;
  }
  matmul_bf16_x_bfp16_packed_f32(pA, pB_bytes, pC);
}

#ifdef OPENFISH_A_BFP16
// openfish (I part 2, experimental/norm_pack): wqkv + rope with packed bfp16 A. The two extra K chunks of A carry the
// table tile's bf16 bytes (the bf16 kernel's L1 A layout [DIM_M/8][DIM_K/8][8][8], 8 KB) split over two packed tiles
// (TA bytes each): the ROT step copies the first TA bytes into lut and sets flag; the SKIP step copies the rest when
// flag is set (both steps of a PLAIN column tile do nothing). Otherwise as matmul_bf16_x_bfp16_lut_f32.
void matmul_bfp16_x_bfp16_lut_f32(uint8_t *pA, uint8_t *pB_bytes, float *pC, bfloat16 *lut, int32_t *flag) {
  constexpr unsigned TA = DIM_M * DIM_K * 9 / 8, TL = DIM_M * DIM_K * 2;
  static_assert(TA % 32 == 0 && (TL - TA) % 32 == 0 && TL > TA && TL <= 2 * TA, "table tile over two packed A tiles");
  uint8_t *lb = reinterpret_cast<uint8_t *>(lut);
  const uint8_t e0 = pB_bytes[0];
  if ((e0 == ROPEA_MARK_ROT || e0 == ROPEA_MARK_PLAIN) && pB_bytes[9] == e0) {
    if (e0 == ROPEA_MARK_ROT) {
      for (unsigned i = 0; i < TA; i += 32) aie::store_v(lb + i, aie::load_v<32>(pA + i));
    }
    flag[0] = e0 == ROPEA_MARK_ROT;
    return;
  }
  if (e0 == ROPEA_MARK_SKIP && pB_bytes[9] == e0) {
    if (flag[0]) {
      for (unsigned i = 0; i < TL - TA; i += 32) aie::store_v(lb + TA + i, aie::load_v<32>(pA + i));
    }
    return;
  }
  matmul_bfp16_x_bfp16_packed_f32(pA, pB_bytes, pC);
}
#endif

// src / dst: [DIM_N/8][DIM_M/8][8][8] (the drain layout); lut: the L1 A layout [DIM_M/8][DIM_K/8][8][8] of the table
// tile (column d = [cos 0..31 | sin 0..31]). Element (m, n) of a block sits at the same inner offset in both. The
// tile is one head (DIM_N = DIM_K = 64): column n pairs with n + 32. First the default output conversion, then
// kernels/rope's per-element ops (rope_rows.cc) on those bf16 values.
void f32_rope_to_bf16_mn(float *src, bfloat16 *lut, int32_t *flag, bfloat16 *dst) {
  KTRACE_BEGIN(OUT_CONVERT);
  static_assert(DIM_N == DIM_K && DIM_N % 16 == 0, "the tile must be one head: DIM_N == DIM_K (head_dim)");
  constexpr unsigned VW = 16, MB = DIM_M / 8, NB = DIM_N / 8, HB = NB / 2, KB = DIM_K / 8;
  ::aie::set_rounding(round_mode);
  f32_to_bf16_mn_impl<DIM_M, DIM_N>(src, dst);
  if (flag[0]) {
    ::aie::set_rounding(ROPE_ROUNDING);
    for (unsigned mb = 0; mb < MB; ++mb) {
      for (unsigned nb = 0; nb < HB; ++nb) {
        bfloat16 *p1 = dst + (nb * MB + mb) * 64;
        bfloat16 *p2 = dst + ((nb + HB) * MB + mb) * 64;
        const bfloat16 *pc = lut + (mb * KB + nb) * 64;
        const bfloat16 *ps = lut + (mb * KB + nb + HB) * 64;
        for (unsigned v = 0; v < 64; v += VW) {
          ::aie::vector<bfloat16, VW> x1 = ::aie::load_v<VW>(p1 + v);
          ::aie::vector<bfloat16, VW> x2 = ::aie::load_v<VW>(p2 + v);
          ::aie::vector<bfloat16, VW> cos_v = ::aie::load_v<VW>(pc + v);
          ::aie::vector<bfloat16, VW> sin_v = ::aie::load_v<VW>(ps + v);
          ::aie::vector<bfloat16, VW> out1 =
              ::aie::sub(::aie::mul(x1, cos_v), ::aie::mul(x2, sin_v));
          ::aie::vector<bfloat16, VW> out2 =
              ::aie::add(::aie::mul(x1, sin_v), ::aie::mul(x2, cos_v));
          ::aie::store_v(p1 + v, out1);
          ::aie::store_v(p2 + v, out2);
        }
      }
    }
  }
  KTRACE_END(OUT_CONVERT);
}
#endif // OPENFISH_EPILOGUE_ROPE_A

void f32_to_bf16_mn(float *src, bfloat16 *dst) {
  KTRACE_BEGIN(OUT_CONVERT);
  ::aie::set_rounding(round_mode);
  f32_to_bf16_mn_impl<DIM_M, DIM_N>(src, dst);
  KTRACE_END(OUT_CONVERT);
}

} // extern "C"
