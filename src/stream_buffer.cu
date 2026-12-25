#include "stream_buffer.cuh"

// Allocates memory on the GPU 
void allocateDeviceBuffer(StreamBuffer& buf, size_t pairs, size_t max_q_elems, size_t max_t_elems) {
    buf.num_pairs = pairs;
    buf.total_query_elements = max_q_elems;
    buf.total_target_elements = max_t_elems;

    CHECK_CUDA(cudaMalloc(&buf.d_queries, max_q_elems * sizeof(int8_t)));
    CHECK_CUDA(cudaMalloc(&buf.d_targets, max_t_elems * sizeof(int8_t)));
    
    CHECK_CUDA(cudaMalloc(&buf.d_query_lengths, pairs * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&buf.d_target_lengths, pairs * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&buf.d_query_offsets, pairs * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&buf.d_target_offsets, pairs * sizeof(int32_t)));
    
    CHECK_CUDA(cudaMalloc(&buf.d_alignment_scores, pairs * sizeof(int32_t)));
    
    buf.initSync();
}

void freeDeviceBuffer(StreamBuffer& buf) {
    CHECK_CUDA(cudaFree(buf.d_queries));
    CHECK_CUDA(cudaFree(buf.d_targets));
    CHECK_CUDA(cudaFree(buf.d_query_lengths));
    CHECK_CUDA(cudaFree(buf.d_target_lengths));
    CHECK_CUDA(cudaFree(buf.d_query_offsets));
    CHECK_CUDA(cudaFree(buf.d_target_offsets));
    CHECK_CUDA(cudaFree(buf.d_alignment_scores));
    
    CHECK_CUDA(cudaStreamDestroy(buf.stream));
    CHECK_CUDA(cudaEventDestroy(buf.compute_finished_event));
}

// Allocates host memory that is page-locked (pinned) for fast PCIe transfers
void allocateHostPinnedBuffer(HostBuffer& buf, size_t pairs, size_t max_q_elems, size_t max_t_elems) {
    buf.num_pairs = pairs;
    buf.total_query_elements = max_q_elems;
    buf.total_target_elements = max_t_elems;

    CHECK_CUDA(cudaMallocHost(&buf.h_queries, max_q_elems * sizeof(int8_t)));
    CHECK_CUDA(cudaMallocHost(&buf.h_targets, max_t_elems * sizeof(int8_t)));
    
    CHECK_CUDA(cudaMallocHost(&buf.h_query_lengths, pairs * sizeof(int32_t)));
    CHECK_CUDA(cudaMallocHost(&buf.h_target_lengths, pairs * sizeof(int32_t)));
    CHECK_CUDA(cudaMallocHost(&buf.h_query_offsets, pairs * sizeof(int32_t)));
    CHECK_CUDA(cudaMallocHost(&buf.h_target_offsets, pairs * sizeof(int32_t)));
    
    CHECK_CUDA(cudaMallocHost(&buf.h_alignment_scores, pairs * sizeof(int32_t)));
}

void freeHostPinnedBuffer(HostBuffer& buf) {
    CHECK_CUDA(cudaFreeHost(buf.h_queries));
    CHECK_CUDA(cudaFreeHost(buf.h_targets));
    CHECK_CUDA(cudaFreeHost(buf.h_query_lengths));
    CHECK_CUDA(cudaFreeHost(buf.h_target_lengths));
    CHECK_CUDA(cudaFreeHost(buf.h_query_offsets));
    CHECK_CUDA(cudaFreeHost(buf.h_target_offsets));
    CHECK_CUDA(cudaFreeHost(buf.h_alignment_scores));
}

// Unified Memory allocation (accessible from both CPU and GPU)
void allocateUnifiedBuffer(UnifiedBuffer& buf, size_t pairs, size_t max_q_elems, size_t max_t_elems) {
    buf.num_pairs = pairs;
    buf.total_query_elements = max_q_elems;
    buf.total_target_elements = max_t_elems;

    CHECK_CUDA(cudaMallocManaged(&buf.queries, max_q_elems * sizeof(int8_t)));
    CHECK_CUDA(cudaMallocManaged(&buf.targets, max_t_elems * sizeof(int8_t)));
    
    CHECK_CUDA(cudaMallocManaged(&buf.query_lengths, pairs * sizeof(int32_t)));
    CHECK_CUDA(cudaMallocManaged(&buf.target_lengths, pairs * sizeof(int32_t)));
    CHECK_CUDA(cudaMallocManaged(&buf.query_offsets, pairs * sizeof(int32_t)));
    CHECK_CUDA(cudaMallocManaged(&buf.target_offsets, pairs * sizeof(int32_t)));
    
    CHECK_CUDA(cudaMallocManaged(&buf.alignment_scores, pairs * sizeof(int32_t)));
}

void freeUnifiedBuffer(UnifiedBuffer& buf) {
    CHECK_CUDA(cudaFree(buf.queries));
    CHECK_CUDA(cudaFree(buf.targets));
    CHECK_CUDA(cudaFree(buf.query_lengths));
    CHECK_CUDA(cudaFree(buf.target_lengths));
    CHECK_CUDA(cudaFree(buf.query_offsets));
    CHECK_CUDA(cudaFree(buf.target_offsets));
    CHECK_CUDA(cudaFree(buf.alignment_scores));
}
