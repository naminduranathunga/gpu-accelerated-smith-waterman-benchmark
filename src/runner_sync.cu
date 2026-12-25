#include "stream_buffer.cuh"
#include <vector>

extern __global__ void smithWatermanWarpKernel(
    const int8_t* queries, const int8_t* targets,
    const int32_t* q_lengths, const int32_t* t_lengths,
    const int32_t* q_offsets, const int32_t* t_offsets,
    int32_t* alignment_scores, int32_t num_pairs
);

// Technique 1: Sequential Synchronous execution
void run_sync(HostBuffer& host_buf, StreamBuffer& device_buf) {
    // 1. Host to Device Transfer (Synchronous)
    CHECK_CUDA(cudaMemcpy(device_buf.d_queries, host_buf.h_queries, host_buf.total_query_elements * sizeof(int8_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_buf.d_targets, host_buf.h_targets, host_buf.total_target_elements * sizeof(int8_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_buf.d_query_lengths, host_buf.h_query_lengths, host_buf.num_pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_buf.d_target_lengths, host_buf.h_target_lengths, host_buf.num_pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_buf.d_query_offsets, host_buf.h_query_offsets, host_buf.num_pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(device_buf.d_target_offsets, host_buf.h_target_offsets, host_buf.num_pairs * sizeof(int32_t), cudaMemcpyHostToDevice));

    // 2. Kernel Execution (Synchronous to default stream)
    int threads_per_block = 256;
    int warps_per_block = threads_per_block / 32;
    int blocks = (host_buf.num_pairs + warps_per_block - 1) / warps_per_block;
    
    smithWatermanWarpKernel<<<blocks, threads_per_block>>>(
        device_buf.d_queries, device_buf.d_targets,
        device_buf.d_query_lengths, device_buf.d_target_lengths,
        device_buf.d_query_offsets, device_buf.d_target_offsets,
        device_buf.d_alignment_scores, host_buf.num_pairs
    );
    CHECK_CUDA(cudaDeviceSynchronize());

    // 3. Device to Host Transfer (Synchronous)
    CHECK_CUDA(cudaMemcpy(host_buf.h_alignment_scores, device_buf.d_alignment_scores, host_buf.num_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost));
}
