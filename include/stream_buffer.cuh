#ifndef STREAM_BUFFER_CUH
#define STREAM_BUFFER_CUH

#include <cuda_runtime.h>
#include <cstdint>
#include <iostream>

#define CHECK_CUDA(call)                                                 \
    do {                                                                 \
        cudaError_t err = call;                                          \
        if (err != cudaSuccess) {                                        \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err)       \
                      << " at " << __FILE__ << ":" << __LINE__ << "\n";  \
            exit(EXIT_FAILURE);                                          \
        }                                                                \
    } while (0)

// Represents a single batch of sequences on the Device
struct StreamBuffer {
    // 1. Flattened Sequence Arrays (Structure of Arrays format)
    int8_t* d_queries;
    int8_t* d_targets;

    // 2. Metadata & Indexing
    int32_t* d_query_lengths;
    int32_t* d_target_lengths;
    int32_t* d_query_offsets;
    int32_t* d_target_offsets;

    // 3. Results Buffer
    int32_t* d_alignment_scores;

    // 4. Asynchronous Control Elements
    cudaStream_t stream;
    cudaEvent_t compute_finished_event;
    
    // Limits
    size_t num_pairs;
    size_t total_query_elements;
    size_t total_target_elements;

    void initSync() {
       CHECK_CUDA(cudaStreamCreate(&stream));
       CHECK_CUDA(cudaEventCreate(&compute_finished_event));
    }
};

// Represents the host-side pinned memory buffers for fast PCIe transfers
struct HostBuffer {
    int8_t* h_queries;
    int8_t* h_targets;
    int32_t* h_query_lengths;
    int32_t* h_target_lengths;
    int32_t* h_query_offsets;
    int32_t* h_target_offsets;
    int32_t* h_alignment_scores;
    
    size_t num_pairs;
    size_t total_query_elements;
    size_t total_target_elements;
};

// Unified Memory Buffer for Technique 5
struct UnifiedBuffer {
    int8_t* queries;
    int8_t* targets;
    int32_t* query_lengths;
    int32_t* target_lengths;
    int32_t* query_offsets;
    int32_t* target_offsets;
    int32_t* alignment_scores;
    
    size_t num_pairs;
    size_t total_query_elements;
    size_t total_target_elements;
};

// Functions to allocate and free these buffers
void allocateDeviceBuffer(StreamBuffer& buf, size_t pairs, size_t max_q_elems, size_t max_t_elems);
void freeDeviceBuffer(StreamBuffer& buf);

void allocateHostPinnedBuffer(HostBuffer& buf, size_t pairs, size_t max_q_elems, size_t max_t_elems);
void freeHostPinnedBuffer(HostBuffer& buf);

void allocateUnifiedBuffer(UnifiedBuffer& buf, size_t pairs, size_t max_q_elems, size_t max_t_elems);
void freeUnifiedBuffer(UnifiedBuffer& buf);

#endif
