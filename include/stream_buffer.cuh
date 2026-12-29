#ifndef STREAM_BUFFER_CUH
#define STREAM_BUFFER_CUH

#include <cuda_runtime.h>
#include <cstdint>
#include <iostream>
#include <vector>

#define CHECK_CUDA(call)                                                 \
    do {                                                                 \
        cudaError_t err = call;                                          \
        if (err != cudaSuccess) {                                        \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err)       \
                      << " at " << __FILE__ << ":" << __LINE__ << "\n";  \
            exit(EXIT_FAILURE);                                          \
        }                                                                \
    } while (0)

// Timing results returned by each benchmark runner
struct BenchmarkTiming {
    double transfer_time_ms = 0.0;
    double kernel_time_ms = 0.0;
    double latency_ms = 0.0;
};

// Read-only view of preprocessed sequences and all-vs-all pair layout
struct SequenceDataset {
    const int8_t* q_data;
    const int32_t* q_len;
    const int64_t* q_off;
    size_t num_queries;

    const int8_t* t_data;
    const int32_t* t_len;
    const int64_t* t_off;
    size_t num_targets;

    size_t total_pairs;
    size_t batch_size;
};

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

    // 4. Asynchronous Control & Timing Elements
    cudaStream_t stream;
    cudaEvent_t compute_finished_event;
    cudaEvent_t h2d_start_event;
    cudaEvent_t kernel_start_event;
    cudaEvent_t d2h_finished_event;

    // Active batch counts
    size_t num_pairs;
    size_t total_query_elements;
    size_t total_target_elements;

    void initSync() {
        CHECK_CUDA(cudaStreamCreate(&stream));
        CHECK_CUDA(cudaEventCreate(&compute_finished_event));
        CHECK_CUDA(cudaEventCreate(&h2d_start_event));
        CHECK_CUDA(cudaEventCreate(&kernel_start_event));
        CHECK_CUDA(cudaEventCreate(&d2h_finished_event));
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

// Allocation and deallocation
void allocateDeviceBuffer(StreamBuffer& buf, size_t pairs, size_t max_q_elems, size_t max_t_elems);
void freeDeviceBuffer(StreamBuffer& buf);

void allocateHostPinnedBuffer(HostBuffer& buf, size_t pairs, size_t max_q_elems, size_t max_t_elems);
void freeHostPinnedBuffer(HostBuffer& buf);

void allocateUnifiedBuffer(UnifiedBuffer& buf, size_t pairs, size_t max_q_elems, size_t max_t_elems);
void freeUnifiedBuffer(UnifiedBuffer& buf);

// Batch packing and shared CUDA transfer/launch helpers
void packBatchHost(const SequenceDataset& ds, size_t batch_idx, HostBuffer& hb);
void packBatchUnified(const SequenceDataset& ds, size_t batch_idx, UnifiedBuffer& ub);
void copyBatchH2DAsync(const HostBuffer& hb, StreamBuffer& db);
void copyBatchD2HAsync(HostBuffer& hb, StreamBuffer& db);
void launchSWKernel(StreamBuffer& db, int32_t num_pairs, cudaStream_t stream = 0);
BenchmarkTiming runPipelinedRing(const SequenceDataset& ds,
                                 HostBuffer* host_bufs,
                                 StreamBuffer* device_bufs,
                                 int num_batches,
                                 int pool_size,
                                 std::vector<int32_t>& scores_out);

#endif
