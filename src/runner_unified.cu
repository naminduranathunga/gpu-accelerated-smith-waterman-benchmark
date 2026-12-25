#include "stream_buffer.cuh"

extern __global__ void smithWatermanWarpKernel(
    const int8_t* queries, const int8_t* targets,
    const int32_t* q_lengths, const int32_t* t_lengths,
    const int32_t* q_offsets, const int32_t* t_offsets,
    int32_t* alignment_scores, int32_t num_pairs
);

// Technique 5: Unified Memory
// Data is already copied into UnifiedBuffer before calling this function.
// The CUDA driver handles page migration automatically.
void run_unified(UnifiedBuffer& ubuf) {
    // Maxwell doesn't concurrently access CPU and GPU unified memory well during kernel execution,
    // so we just launch the kernel and synchronize.
    
    int threads_per_block = 256;
    int warps_per_block = threads_per_block / 32;
    int blocks = (ubuf.num_pairs + warps_per_block - 1) / warps_per_block;
    
    smithWatermanWarpKernel<<<blocks, threads_per_block>>>(
        ubuf.queries, ubuf.targets,
        ubuf.query_lengths, ubuf.target_lengths,
        ubuf.query_offsets, ubuf.target_offsets,
        ubuf.alignment_scores, ubuf.num_pairs
    );
    
    CHECK_CUDA(cudaDeviceSynchronize());
    // Data is implicitly transferred back when CPU accesses ubuf.alignment_scores
}
