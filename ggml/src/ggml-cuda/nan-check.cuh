#pragma once

#include "common.cuh"

#include <string>
#include <vector>

struct ggml_cuda_nan_item {
    const void * data;
    int64_t n_elems;
    int64_t ne0;   // row width, to name the row of the first bad element
    int type;      // ggml_type: f32, f16, bf16, q8_0, q4_0
};

// GGML_CUDA_NAN_CHECK=1 turns the scan on, GGML_CUDA_NAN_CHECK_MAX caps the elements of one tensor (4 Mi by default)
bool ggml_cuda_nan_check_enabled(void);
int64_t ggml_cuda_nan_check_max(void);

// take the counters of a device when it is opened, from its physical id: they are never allocated on the scan path,
// where a wait for the device would hang on the hosted MoE blocks that wait for the host
void ggml_cuda_nan_state_init(int device, int physical);

// scan each item on the device's stream, and report the counts of the scans that have finished: once per name, and
// again when the count jumps. names is moved away, the report is of a later graph compute.
void ggml_cuda_nan_scan(ggml_backend_cuda_context & ctx, const ggml_cuda_nan_item * items,
                        std::vector<std::string> & names, int n_items);
