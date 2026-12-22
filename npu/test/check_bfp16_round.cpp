// Packs a float32 [N, K] weight (bf16-rounded here) with src/npu_bfp16_pack.h in both roundings, unpacks it again
// (value = int8 * 2^(e - 133)) and prints one JSON line per rounding: how far the packed weights are from the bf16
// ones. Used by check_bfp16_round.py; without an input file it uses a synthetic weight.
//   usage: check_bfp16_round [in.f32 N K]      (tiles fixed at tile_n 64, tile_k_l1 128, as in kernels/gemm_bfp16w)
#include "../../src/npu_bfp16_pack.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using npu_bfp16::Rounding;

static float bf16_round(float x) {  // round to nearest even, as nn_npu's f32_to_bf16
    uint32_t b;
    std::memcpy(&b, &x, 4);
    b = (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u;
    std::memcpy(&x, &b, 4);
    return x;
}

// Inverse of pack_weight: packed bytes -> float32 [N, K].
static std::vector<float> unpack(const std::vector<uint8_t> &p, uint64_t N, uint64_t K, uint64_t tn, uint64_t tk) {
    std::vector<float> w(N * K);
    const uint64_t Kb = K / tk, tb = npu_bfp16::tile_bytes(tn, tk);
    for (uint64_t nb = 0; nb < N / tn; ++nb)
        for (uint64_t kb = 0; kb < Kb; ++kb) {
            const uint8_t *rec = p.data() + (nb * Kb + kb) * tb;
            for (uint64_t nbi = 0; nbi < tn / 8; ++nbi)
                for (uint64_t kbi = 0; kbi < tk / 8; ++kbi)
                    for (uint64_t ni = 0; ni < 8; ++ni, rec += 9) {
                        const uint64_t n = nb * tn + nbi * 8 + ni, k0 = kb * tk + kbi * 8;
                        for (int j = 0; j < 8; ++j)
                            w[n * K + k0 + j] = (float)std::ldexp((double)(int8_t)rec[1 + j], (int)rec[0] - 133);
                    }
        }
    return w;
}

int main(int argc, char **argv) {
    uint64_t N = 512, K = 512;
    std::vector<float> w;
    if (argc == 4) {
        N = std::strtoull(argv[2], nullptr, 10);
        K = std::strtoull(argv[3], nullptr, 10);
        w.resize(N * K);
        FILE *f = fopen(argv[1], "rb");
        if (!f || fread(w.data(), 4, w.size(), f) != w.size()) return 1;
        fclose(f);
    } else {  // synthetic: normal with a few large outliers per row
        std::mt19937 rng(0);
        std::normal_distribution<float> nd(0.f, 0.05f);
        w.resize(N * K);
        for (auto &x : w) x = nd(rng) * ((rng() % 64) ? 1.f : 8.f);
    }
    const uint64_t tn = 64, tk = 128;
    for (auto &x : w) x = bf16_round(x);
    for (Rounding mode : {Rounding::kTruncate, Rounding::kNearest}) {
        std::vector<uint8_t> p((N / tn) * (K / tk) * npu_bfp16::tile_bytes(tn, tk));
        npu_bfp16::pack_weight(w.data(), N, K, tn, tk, p.data(), 0, N / tn, mode);
        const std::vector<float> d = unpack(p, N, K, tn, tk);
        double sum_abs = 0, sum_err = 0, sum_abs_err = 0, ch_min = 1e9, ch_max = -1e9, ch_mean = 0;
        uint64_t down = 0, up = 0, zeroed = 0, nonzero = 0;
        for (uint64_t n = 0; n < N; ++n) {
            double s = 0, sa = 0;
            for (uint64_t k = 0; k < K; ++k) {
                const double x = w[n * K + k], e = (double)d[n * K + k] - x;
                s += e;
                sa += std::fabs(x);
                sum_abs_err += std::fabs(e);
                down += e < 0;
                up += e > 0;
                if (x != 0) {
                    ++nonzero;
                    zeroed += d[n * K + k] == 0;
                }
            }
            sum_err += s;
            sum_abs += sa;
            const double rel = sa > 0 ? 100.0 * s / sa : 0;  // channel's sum shift, % of its sum of |w|
            ch_min = std::min(ch_min, rel);
            ch_max = std::max(ch_max, rel);
            ch_mean += rel / N;
        }
        printf("{\"rounding\": \"%s\", \"N\": %llu, \"K\": %llu, \"mean_err_pct_of_mean_abs\": %.4f, "
               "\"mean_abs_err_pct_of_mean_abs\": %.4f, \"moved_down_pct\": %.1f, \"moved_up_pct\": %.1f, "
               "\"zeroed_pct\": %.2f, \"channel_sum_shift_pct\": {\"min\": %.3f, \"mean\": %.3f, \"max\": %.3f}}\n",
               mode == Rounding::kNearest ? "nearest" : "truncate", (unsigned long long)N, (unsigned long long)K,
               100 * sum_err / sum_abs, 100 * sum_abs_err / sum_abs, 100.0 * down / (N * K), 100.0 * up / (N * K),
               100.0 * zeroed / std::max<uint64_t>(nonzero, 1), ch_min, ch_mean, ch_max);
    }
    return 0;
}
