#include "stream_buffer.cuh"
#include <algorithm>
#include <chrono>
#include <cstring>

extern __global__ void smithWatermanWarpKernel(
    const int8_t* queries, const int8_t* targets,
    const int32_t* q_lengths, const int32_t* t_lengths,
    const int32_t* q_offsets, const int32_t* t_offsets,
    int32_t* alignment_scores, int32_t num_pairs
);

// Technique 5: Unified Memory
// The CUDA driver handles page migration automatically across PCIe.
BenchmarkTiming run_unified(const SequenceDataset& ds,
                            UnifiedBuffer& ubuf,
                            int num_batches,
                            std::vector<int32_t>& scores_out) {
    BenchmarkTiming timing;
    scores_out.assign(ds.total_pairs, 0);

    cudaEvent_t ev_kern_start, ev_kern_end;
    CHECK_CUDA(cudaEventCreate(&ev_kern_start));
    CHECK_CUDA(cudaEventCreate(&ev_kern_end));

    auto wall_start = std::chrono::high_resolution_clock::now();

    for (int b = 0; b < num_batches; ++b) {
        packBatchUnified(ds, static_cast<size_t>(b), ubuf);

        int threads_per_block = 256;
        int warps_per_block = threads_per_block / 32;
        int blocks = (static_cast<int>(ubuf.num_pairs) + warps_per_block - 1) / warps_per_block;

        CHECK_CUDA(cudaEventRecord(ev_kern_start, 0));
        smithWatermanWarpKernel<<<blocks, threads_per_block>>>(
            ubuf.queries, ubuf.targets,
            ubuf.query_lengths, ubuf.target_lengths,
            ubuf.query_offsets, ubuf.target_offsets,
            ubuf.alignment_scores, static_cast<int32_t>(ubuf.num_pairs)
        );
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaEventRecord(ev_kern_end, 0));
        CHECK_CUDA(cudaDeviceSynchronize());

        float kern_ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&kern_ms, ev_kern_start, ev_kern_end));
        timing.kernel_time_ms += static_cast<double>(kern_ms);

        // Implicit D2H page migration occurs as CPU reads ubuf.alignment_scores
        size_t dst_offset = static_cast<size_t>(b) * ds.batch_size;
        std::memcpy(scores_out.data() + dst_offset, ubuf.alignment_scores, ubuf.num_pairs * sizeof(int32_t));
    }

    auto wall_end = std::chrono::high_resolution_clock::now();
    timing.latency_ms = std::chrono::duration<double, std::milli>(wall_end - wall_start).count();
    timing.transfer_time_ms = std::max(0.0, timing.latency_ms - timing.kernel_time_ms);

    CHECK_CUDA(cudaEventDestroy(ev_kern_start));
    CHECK_CUDA(cudaEventDestroy(ev_kern_end));

    return timing;
}
