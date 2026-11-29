#include "nan-check.cuh"
#include "moe-cache.cuh"

#include "ggml.h"

#include <algorithm>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

// a NaN or an infinity read from the bits: f16 has 5 exponent bits (0x7C00 up), bf16 and f32 have 8
// out[0] = bad elements, out[1] = NaN of them, out[2] = infinity of them, out[3] = index of the first bad element,
// out[4] = index of the last one
// a bad f16 / bf16 value with a zero mantissa is an infinity, with a non-zero mantissa it is a NaN

static __device__ __forceinline__ void k_nan_report(const bool nan, const bool inf, const long long idx, int32_t * out) {
    if (nan) {
        atomicAdd(out + 1, 1);
    }
    if (inf) {
        atomicAdd(out + 2, 1);
    }
    if (nan || inf) {
        atomicMin((unsigned *) (out + 3), (unsigned) idx);
        atomicMax((unsigned *) (out + 4), (unsigned) idx);
    }
}

static __device__ __forceinline__ void k_nan_bits16(const uint16_t h, const int32_t exp, const int32_t man, const long long idx, int32_t * out) {
    if ((h & 0x7FFF) >= exp) {
        k_nan_report((h & man) != 0, (h & man) == 0, idx, out);
    }
}

static __global__ void k_nan_f32(const float * x, const long long n, int32_t * out) {
    const long long stride = (long long) blockDim.x * gridDim.x;

    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const uint32_t b = __float_as_uint(x[i]);

        if ((b & 0x7FFFFFFFu) >= 0x7F800000u) {
            k_nan_report((b & 0x007FFFFFu) != 0, (b & 0x007FFFFFu) == 0, i, out);
        }
    }
}

static __global__ void k_nan_f16(const uint16_t * x, const long long n, int32_t * out) {
    const long long stride = (long long) blockDim.x * gridDim.x;

    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        k_nan_bits16(x[i], 0x7C00, 0x03FF, i, out);
    }
}

static __global__ void k_nan_bf16(const uint16_t * x, const long long n, int32_t * out) {
    const long long stride = (long long) blockDim.x * gridDim.x;

    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        k_nan_bits16(x[i], 0x7F80, 0x007F, i, out);
    }
}

// the scales of q8_0 and q4_0 blocks are halves: a bad scale makes every value of the block a NaN or an infinity
// out[3] holds the block index, one block per 32 elements

static __global__ void k_nan_q(const uint16_t * x, const long long n_blocks, const int scale_stride, int32_t * out) {
    const long long stride = (long long) blockDim.x * gridDim.x;

    for (long long b = (long long) blockIdx.x * blockDim.x + threadIdx.x; b < n_blocks; b += stride) {
        k_nan_bits16(x[b*scale_stride], 0x7C00, 0x03FF, b, out);
    }
}

bool ggml_cuda_nan_check_enabled(void) {
    static const bool on = getenv("GGML_CUDA_NAN_CHECK") != nullptr && atoi(getenv("GGML_CUDA_NAN_CHECK")) != 0;

    return on;
}

int64_t ggml_cuda_nan_check_max(void) {
    static const int64_t max = []() {
        const char * e = getenv("GGML_CUDA_NAN_CHECK_MAX");
        return e ? (int64_t) atoll(e) : (int64_t) 4 * 1024 * 1024;
    }();

    return max;
}

// the counters are taken when the device is opened: cudaMalloc / cudaFree wait for the device, and a hosted MoE block of
// a launched graph waits for the host thread for its missed experts, so nothing here may ever wait for the GPU
static constexpr int NAN_CHECK_MAX_ITEMS = 16384;
static constexpr int NAN_CHECK_SLOTS     = 4;       // scans in flight, their counts read at a later call
static constexpr int64_t NAN_CHECK_ELEMS = 16*1024*1024;  // elements of one graph compute

struct ggml_cuda_nan_slot {
    int32_t * d_count = nullptr;  // 5 int per item
    int32_t * h_count = nullptr;  // pinned mirror
    cudaEvent_t ev = nullptr;
    int n_items = 0;              // 0: nothing waiting to be reported
    std::vector<int64_t> ne0;
    std::vector<std::string> names;
};

struct ggml_cuda_nan_state {
    ggml_cuda_nan_slot slot[NAN_CHECK_SLOTS];
    unsigned seq = 0;
    bool alloc_failed = false;
    std::vector<std::pair<std::string, int32_t>> seen;  // the reported names with their count
};

static ggml_cuda_nan_state g_nan_state[GGML_CUDA_MAX_DEVICES];

static int nan_blocks_of(const ggml_cuda_nan_item & it) {
    return std::min(1024, (int) std::max<int64_t>(1, it.n_elems / (256*8)));
}

void ggml_cuda_nan_state_init(int device, int physical) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    ggml_cuda_nan_state & st = g_nan_state[device];
    if (st.slot[0].d_count || st.alloc_failed) {
        return;
    }
    // not ggml_cuda_set_device: ggml_cuda_info() is still being built here
    CUDA_CHECK(cudaSetDevice(physical));
    for (int k = 0; k < NAN_CHECK_SLOTS; ++k) {
        ggml_cuda_nan_slot & sl = st.slot[k];
        if (cudaMalloc((void **) &sl.d_count, NAN_CHECK_MAX_ITEMS*5*sizeof(int32_t)) != cudaSuccess ||
                cudaHostAlloc((void **) &sl.h_count, NAN_CHECK_MAX_ITEMS*5*sizeof(int32_t), 0) != cudaSuccess ||
                cudaEventCreateWithFlags(&sl.ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            st.alloc_failed = true;
            GGML_LOG_WARN("nan_check: dev %d: off, its counters could not be allocated\n", device);
            return;
        }
    }
    GGML_LOG_INFO("nan_check: dev %d: on, %d tensors of a graph compute, %lld elements each at most\n", device,
                  NAN_CHECK_MAX_ITEMS, (long long) ggml_cuda_nan_check_max());
}

// an offender is printed the first time its name is seen, and again when its count jumps: a few stale padding elements
// and a whole poisoned tensor are two different events
static void ggml_cuda_nan_report(ggml_backend_cuda_context & ctx, ggml_cuda_nan_state & st, ggml_cuda_nan_slot & sl) {
    int n_new  = 0;
    int n_grew = 0;

    for (int i = 0; i < sl.n_items; ++i) {
        const int32_t nan = sl.h_count[5*i + 1];
        const int32_t inf = sl.h_count[5*i + 2];
        const int32_t bad = nan + inf;

        if (bad == 0) {
            continue;
        }

        auto it = std::find_if(st.seen.begin(), st.seen.end(),
                               [&sl, i](const std::pair<std::string, int32_t> & e) { return e.first == sl.names[i]; });
        const bool fresh = it == st.seen.end();

        if (fresh) {
            if (st.seen.size() >= 4096) {
                ++n_new;  // counted, not printed: the name list is full
                continue;
            }
            st.seen.emplace_back(sl.names[i], bad);
        } else if (bad < 2*it->second || bad < 64) {
            continue;
        } else {
            ++n_grew;
        }

        const long long first = sl.h_count[5*i + 3];
        const long long last  = sl.h_count[5*i + 4];
        const int64_t   ne0   = sl.ne0[i] > 0 ? sl.ne0[i] : 1;

        if (fresh) {
            if (n_new < 128) {
                GGML_LOG_WARN("nan_check: dev %d: %s: %d bad (%d nan, %d inf), first at %lld = row %lld, last at %lld"
                              " = row %lld\n", ctx.device, sl.names[i].c_str(), bad, nan, inf, first, first / ne0,
                              last, last / ne0);
            }

            ++n_new;
        } else {
            if (n_grew <= 128) {
                GGML_LOG_WARN("nan_check: dev %d: %s grows: %d bad (%d nan, %d inf) was %d, first at %lld = row %lld\n",
                              ctx.device, sl.names[i].c_str(), bad, nan, inf, it->second, first, first / ne0);
            }

            it->second = bad;
        }
    }

    if (n_new > 128) {
        GGML_LOG_WARN("nan_check: dev %d: %d more tensors hold a NaN or an infinity for the first time\n", ctx.device,
                      n_new - 128);
    }

    if (n_grew > 128) {
        GGML_LOG_WARN("nan_check: dev %d: %d more tensors hold many more of them than last time\n", ctx.device,
                      n_grew - 128);
    }

    sl.n_items = 0;
}

void ggml_cuda_nan_scan(ggml_backend_cuda_context & ctx, const ggml_cuda_nan_item * items,
                        std::vector<std::string> & names, int n_items) {
    if (n_items <= 0) {
        return;
    }

    ggml_cuda_nan_state & st = g_nan_state[ctx.device];

    if (st.alloc_failed) {
        return;
    }

    if (ggml_cuda_moe_hosted_waiting(ctx.device)) {
        return;  // a block of this device waits for this thread: no driver call, nothing queued behind its spin
    }

    // what the earlier scans left in the pinned mirrors, read with a query, never with a wait for the GPU
    for (int k = 0; k < NAN_CHECK_SLOTS; ++k) {
        ggml_cuda_nan_slot & done = st.slot[k];
        if (done.n_items > 0 && cudaEventQuery(done.ev) == cudaSuccess) {
            ggml_cuda_nan_report(ctx, st, done);
        }
    }

    ggml_cuda_nan_slot & sl = st.slot[st.seq++ % NAN_CHECK_SLOTS];

    if (sl.n_items > 0) {
        return;  // its counts are still on the way
    }

    n_items = std::min(n_items, (int) NAN_CHECK_MAX_ITEMS);

    CUDA_CHECK(cudaMemsetAsync(sl.d_count, 0, n_items*5*sizeof(int32_t), ctx.stream()));

    const int n_threads = 256;
    int     n_scan      = 0;
    int64_t elems       = 0;

    for (int i = 0; i < n_items; ++i) {
        if (elems >= NAN_CHECK_ELEMS) {
            break;
        }
        elems += items[i].n_elems;

        int32_t * out = sl.d_count + 5*i;

        switch (items[i].type) {
            case GGML_TYPE_F32:
                k_nan_f32<<<nan_blocks_of(items[i]), n_threads, 0, ctx.stream()>>>((const float *) items[i].data,
                                                                                   items[i].n_elems, out);
                break;
            case GGML_TYPE_F16:
                k_nan_f16<<<nan_blocks_of(items[i]), n_threads, 0, ctx.stream()>>>((const uint16_t *) items[i].data,
                                                                                   items[i].n_elems, out);
                break;
            case GGML_TYPE_BF16:
                k_nan_bf16<<<nan_blocks_of(items[i]), n_threads, 0, ctx.stream()>>>((const uint16_t *) items[i].data,
                                                                                    items[i].n_elems, out);
                break;
            case GGML_TYPE_Q8_0:
                k_nan_q<<<nan_blocks_of(items[i]), n_threads, 0, ctx.stream()>>>((const uint16_t *) items[i].data,
                                                                                 items[i].n_elems / 32, 17, out);
                break;
            case GGML_TYPE_Q4_0:
                k_nan_q<<<nan_blocks_of(items[i]), n_threads, 0, ctx.stream()>>>((const uint16_t *) items[i].data,
                                                                                 items[i].n_elems / 32, 9, out);
                break;
            default:
                break;
        }

        n_scan = i + 1;
    }

    CUDA_CHECK(cudaMemcpyAsync(sl.h_count, sl.d_count, n_scan*5*sizeof(int32_t), cudaMemcpyDeviceToHost,
                               ctx.stream()));
    CUDA_CHECK(cudaEventRecord(sl.ev, ctx.stream()));

    sl.n_items = n_scan;
    sl.ne0.resize(n_scan);
    for (int i = 0; i < n_scan; ++i) {
        sl.ne0[i] = items[i].ne0;
    }
    sl.names = std::move(names);
    names.clear();
}
