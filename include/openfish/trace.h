#ifndef OPENFISH_TRACE_H
#define OPENFISH_TRACE_H

// Timeline markers for the custom profiler (custom-profiler branch; npu-adapting/profiler-plan.md).
//
// Built with trace=1 (rocm=1 builds only; defines OPENFISH_TRACE): each marker is a roctx range that
// rocprofv3 --marker-trace records with host timestamps on the same clock as the iGPU kernel rows.
// Without trace=1 every macro below compiles to nothing.
//
//   TRACE_PUSH("fc1"); ... TRACE_POP();     a range, C or C++; pushes and pops must pair on one thread
//   TRACE_SCOPE("fc1");                      C++ only: the range ends when the enclosing scope exits
//
// Names should be string literals or otherwise outlive the call.

#ifdef OPENFISH_TRACE

#include <rocprofiler-sdk-roctx/roctx.h>

#define TRACE_PUSH(name) ((void)roctxRangePushA(name))
#define TRACE_POP() ((void)roctxRangePop())

#ifdef __cplusplus
struct openfish_trace_scope_t {
    explicit openfish_trace_scope_t(const char *name) { roctxRangePushA(name); }
    ~openfish_trace_scope_t() { roctxRangePop(); }
    openfish_trace_scope_t(const openfish_trace_scope_t &) = delete;
    openfish_trace_scope_t &operator=(const openfish_trace_scope_t &) = delete;
};
#define OPENFISH_TRACE_CAT2(a, b) a##b
#define OPENFISH_TRACE_CAT(a, b) OPENFISH_TRACE_CAT2(a, b)
#define TRACE_SCOPE(name) openfish_trace_scope_t OPENFISH_TRACE_CAT(openfish_trace_scope_, __LINE__)(name)
#endif

#else

#define TRACE_PUSH(name) ((void)0)
#define TRACE_POP() ((void)0)
#define TRACE_SCOPE(name) ((void)0)

#endif

#endif  // OPENFISH_TRACE_H
