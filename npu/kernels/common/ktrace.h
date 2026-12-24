// ktrace.h — microkernel-profiler markers (npu/ktrace/README.md).
//
// KTRACE_BEGIN(R) / KTRACE_END(R) mark region R in a microkernel. They compile to nothing unless the kernel is built
// with -DOPENFISH_KTRACE=KT_<R>; then only region R's pair becomes event0() / event1() (Peano built-ins,
// aie2pintrin.h: one instruction each, a hardware trace signal with no name or value). One region per build, so the
// driver knows what every event-0 -> event-1 span is. Include after <aie_api/aie.hpp>.
#pragma once

// region ids (shared names across kernels; 0 = none)
#define KT_NONE 0
#define KT_MATMUL 1       // one matmul microkernel call
#define KT_MM_KLOOP 2     // the K loop inside a matmul call (loads, conversions, MACs), once per 2x2 output block
#define KT_OUT_CONVERT 3  // fp32 accumulator -> bf16 output tile
#define KT_ZERO 4         // zeroing the accumulator tile
#define KT_CALL 5         // a whole elementwise call (silu_mul, rope)

#if defined(OPENFISH_KTRACE) && OPENFISH_KTRACE != KT_NONE
#define KTRACE_BEGIN(R)                                                                                                \
  do {                                                                                                                 \
    if constexpr (OPENFISH_KTRACE == KT_##R) event0();                                                                 \
  } while (0)
#define KTRACE_END(R)                                                                                                  \
  do {                                                                                                                 \
    if constexpr (OPENFISH_KTRACE == KT_##R) event1();                                                                 \
  } while (0)
#else
#define KTRACE_BEGIN(R) do {} while (0)
#define KTRACE_END(R) do {} while (0)
#endif

// For kernels whose upstream code already calls event0() / event1() unconditionally (mlir-air's mm_aie2p.cc): default
// builds keep upstream's call, so they stay byte-identical to upstream; ktrace builds (OPENFISH_KTRACE defined) use
// the region logic instead, so only the selected region fires.
#if defined(OPENFISH_KTRACE)
#define KTRACE_BEGIN_KEEP(R) KTRACE_BEGIN(R)
#define KTRACE_END_KEEP(R) KTRACE_END(R)
#else
#define KTRACE_BEGIN_KEEP(R) event0()
#define KTRACE_END_KEEP(R) event1()
#endif
