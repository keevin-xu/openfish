"""M, step 1: which attention paths does the ROCm libtorch slorado links (~/torch-rocm72/libtorch, torch 2.9.1 + ROCm
7.2, aotriton 0.11.1) run on gfx1151, how fast, and how close to slorado's current output?

SUP self-attention, one layer call: q, k, v [N=128, T=1024, H=8, D=64] f16, a two-sided window: query i sees keys
j in [i - 127, i + 128] (attn_window = [127, 128]; TxModel build_attn_window_mask: ones.triu_(-127).tril_(128)).

  current      slorado today (TxModel.cpp sub:sdp_attn): 12 query blocks, each SDPA over its key span with the bool
               window mask, written into a [N, T, C] output through a transposed view; default backend choice
  current/<b>  the same with one SDPA backend forced (math, efficient, flash, cudnn)
  full/<b>     one SDPA call over all T with the full T x T mask
  flash_win    aten._flash_attention_forward with window_size_left 127 / right 128 (no mask), q / k / v in N T H D
               straight from the qkv [N, T, 3, H, D] tensor (no permute)
  flash_win_sw the same with left 128 / right 127 (the order TxModel's unused flash branch passes)
  flash_full   flash, no window (all keys; for timing only)

Step 2 variants (run with TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1; same 12 splits and spans as `current`):
  v_bias       cached additive f16 bias per split (0 / -inf), built once, instead of the bool mask
  v_bias16     the same, stored with the key dim padded to a multiple of 16 and sliced (aligned row stride: SDPA
               need not pad the bias on every call)
  v_eff        aten._efficient_attention_forward directly on q / k / v views in N T H D (no permute) with the
               v_bias16 bias, output [N, q, H, D] copied into the [N, T, C] rows
  v_fix        v_eff with the key span fixed to [qb - 127, qe + 128) (today's span drops each block's last key for
               its last query row); changes the result, for reference only

Per path: ms per layer call (median of R after warm-up), max / mean |diff| vs `current`, and vs an fp32 reference
(float32 masked attention). Exit 0 always (it is a survey).

Run (shell WITHOUT ~/npu-env.sh): ~/p0/exp/sdp_attn/run_probe.sh (see NOTES.md), i.e.
  PYTHONPATH=<dir with torch -> ~/torch-rocm72/libtorch> LD_LIBRARY_PATH=/opt/rocm/lib ~/airenv/bin/python probe_backends.py
"""
import math
import os
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

N = int(os.environ.get("N", 128))
T, H, D = 1024, 8, 64
WU, WL = 127, 128  # attn_window: keys back (win_upper in TxModel) / forward (win_lower)
SPLITS = 12
R = int(os.environ.get("R", 10))
dev = "cuda"


def pad_to(a, b):
    return (a + b - 1) // b * b


def sync():
    torch.cuda.synchronize()


torch.manual_seed(0)
qkv = torch.randn(N, T, 3, H, D, device=dev, dtype=torch.float16)
mask = torch.ones(T, T, device=dev).triu_(-WU).tril_(WL).to(torch.bool)


def current(backend=None):
    p = qkv.permute(2, 0, 3, 1, 4)  # 3 N H T D
    out = torch.empty(N, T, H * D, device=dev, dtype=qkv.dtype)
    ov = out.view(N, T, H, D).transpose(1, 2)
    eps = pad_to((T + SPLITS - 1) // SPLITS, 4)
    for i in range(SPLITS):
        qb = i * eps
        if qb >= T:
            break
        qe = min(T, qb + eps)
        kvb, kve = max(0, qb - WL), min(T, qe + WU)
        q, k, v = p[0][:, :, qb:qe], p[1][:, :, kvb:kve], p[2][:, :, kvb:kve]
        m = mask[qb:qe, kvb:kve]
        if backend is None:
            ov[:, :, qb:qe] = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
        else:
            with sdpa_kernel([backend]):
                ov[:, :, qb:qe] = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
    return out


def full(backend):
    p = qkv.permute(2, 0, 3, 1, 4)
    with sdpa_kernel([backend]):
        o = F.scaled_dot_product_attention(p[0], p[1], p[2], attn_mask=mask)  # N H T D
    return o.transpose(1, 2).reshape(N, T, H * D)


def flash(left, right):
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]  # N T H D views
    o = torch.ops.aten._flash_attention_forward(q, k, v, None, None, T, T, 0.0, False, False, scale=1.0 / math.sqrt(D),
                                                window_size_left=left, window_size_right=right)[0]
    return o.reshape(N, T, H * D)


def reference():  # fp32 masked attention, 16 sequences at a time
    out = torch.empty(N, T, H * D, device=dev, dtype=torch.float32)
    p = qkv.permute(2, 0, 3, 1, 4).float()
    for b in range(0, N, 16):
        q, k, v = p[0][b:b + 16], p[1][b:b + 16], p[2][b:b + 16]
        s = (q @ k.transpose(-1, -2)) / math.sqrt(D)
        s = s.masked_fill(~mask, float("-inf"))
        o = torch.softmax(s, dim=-1) @ v
        out[b:b + 16] = o.transpose(1, 2).reshape(-1, T, H * D)
    return out


def timed(fn):
    fn()
    fn()
    sync()
    ts = []
    for _ in range(R):
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append((time.perf_counter() - t0) * 1e3)
    ts.sort()
    return ts[len(ts) // 2]


print(f"torch {torch.__version__} hip {torch.version.hip} device {torch.cuda.get_device_name(0)} "
      f"arch {torch.cuda.get_device_properties(0).gcnArchName}")
print(f"TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL={os.environ.get('TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL', '')}")
print(f"flash available: {torch.backends.cuda.flash_sdp_enabled()}  mem-efficient: {torch.backends.cuda.mem_efficient_sdp_enabled()}  "
      f"is_flash_attention_available: {getattr(torch.backends.cuda, 'is_flash_attention_available', lambda: '?')()}")
print(f"shape N {N} T {T} H {H} D {D}, window [{WU}, {WL}], R {R}; per layer call (slorado: 36 per 50 reads)")

ref = reference()
base = current()
sync()


def report(name, fn):
    try:
        o = fn()
        sync()
        ms = timed(fn)
        d_cur = (o.float() - base.float()).abs()
        d_ref = (o.float() - ref).abs()
        same = torch.equal(o, base)
        print(f"{name:16s} {ms:9.2f} ms   vs current: {'bit-identical' if same else f'max {d_cur.max().item():.2e} mean {d_cur.mean().item():.2e}'}"
              f"   vs fp32: max {d_ref.max().item():.2e} mean {d_ref.mean().item():.2e}")
    except Exception as e:  # noqa: BLE001
        print(f"{name:16s} failed: {str(e).splitlines()[0][:150]}")


report("current", current)
for b, nm in [(SDPBackend.MATH, "math"), (SDPBackend.EFFICIENT_ATTENTION, "efficient"),
              (SDPBackend.FLASH_ATTENTION, "flash"), (SDPBackend.CUDNN_ATTENTION, "cudnn")]:
    report(f"current/{nm}", lambda b=b: current(b))
for b, nm in [(SDPBackend.MATH, "math"), (SDPBackend.EFFICIENT_ATTENTION, "efficient")]:
    report(f"full/{nm}", lambda b=b: full(b))
# ---- step 2 variants ----
EPS = pad_to((T + SPLITS - 1) // SPLITS, 4)
spans = []
for i in range(SPLITS):
    qb = i * EPS
    if qb >= T:
        break
    qe = min(T, qb + EPS)
    spans.append((qb, qe, max(0, qb - WL), min(T, qe + WU)))
spans_fix = [(qb, qe, max(0, qb - WU), min(T, qe + WL)) for qb, qe, _, _ in spans]


def make_bias(sp, pad16):
    out = []
    for qb, qe, kvb, kve in sp:
        m = mask[qb:qe, kvb:kve]
        kl = kve - kvb
        width = pad_to(kl, 16) if pad16 else kl
        b = torch.full((qe - qb, width), float("-inf"), device=dev, dtype=torch.float16)
        b[:, :kl] = torch.zeros((), device=dev, dtype=torch.float16).masked_fill(~m, float("-inf"))
        out.append(b[:, :kl])
    return out


bias_plain, bias16, bias16_fix = make_bias(spans, False), make_bias(spans, True), make_bias(spans_fix, True)


def v_sdpa(biases):
    p = qkv.permute(2, 0, 3, 1, 4)
    out = torch.empty(N, T, H * D, device=dev, dtype=qkv.dtype)
    ov = out.view(N, T, H, D).transpose(1, 2)
    for (qb, qe, kvb, kve), b in zip(spans, biases):
        ov[:, :, qb:qe] = F.scaled_dot_product_attention(p[0][:, :, qb:qe], p[1][:, :, kvb:kve], p[2][:, :, kvb:kve],
                                                         attn_mask=b)
    return out


def v_eff(sp, biases):
    out = torch.empty(N, T, H * D, device=dev, dtype=qkv.dtype)
    ov = out.view(N, T, H, D)
    for (qb, qe, kvb, kve), b in zip(sp, biases):
        q, k, v = qkv[:, qb:qe, 0], qkv[:, kvb:kve, 1], qkv[:, kvb:kve, 2]  # N L H D views
        o = torch.ops.aten._efficient_attention_forward(q, k, v, b.expand(N, H, qe - qb, kve - kvb), None, None, None, None,
                                                        0.0, 0, False, scale=1.0 / math.sqrt(D))[0]
        ov[:, qb:qe] = o
    return out


report("v_bias", lambda: v_sdpa(bias_plain))
report("v_bias16", lambda: v_sdpa(bias16))
report("v_eff", lambda: v_eff(spans, bias16))
report("v_fix", lambda: v_eff(spans_fix, bias16_fix))
report("flash_win", lambda: flash(WU, WL))
report("flash_win_sw", lambda: flash(WL, WU))
report("flash_full", lambda: flash(-1, -1))
