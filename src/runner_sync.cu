#include "stream_buffer.cuh"
#include <chrono>
#include <cstring>

// Technique 1: Sequential Synchronous execution across all batches
BenchmarkTiming run_sync(const SequenceDataset& ds,
                         HostBuffer& host_buf,
                         StreamBuffer& device_buf,
                         int num_batches,
                         std::vector<int32_t>& scores_out) {
    BenchmarkTiming timing;
    scores_out.assign(ds.total_pairs, 0);

    cudaEvent_t ev_start, ev_h2d_end, ev_kern_end, ev_d2h_end;
    CHECK_CUDA(cudaEventCreate(&ev_start));
    CHECK_CUDA(cudaEventCreate(&ev_h2d_end));
    CHECK_CUDA(cudaEventCreate(&ev_kern_end));
    CHECK_CUDA(cudaEventCreate(&ev_d2h_end));

    auto wall_start = std::chrono::high_resolution_clock::now();

    for (int b = 0; b < num_batches; ++b) {
        packBatchHost(ds, static_cast<size_t>(b), host_buf);

        // 1. Host to Device Transfer (Synchronous on default stream)
        CHECK_CUDA(cudaEventRecord(ev_start, 0));
        CHECK_CUDA(cudaMemcpy(device_buf.d_queries, host_buf.h_queries, host_buf.total_query_elements * sizeof(int8_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(device_buf.d_targets, host_buf.h_targets, host_buf.total_target_elements * sizeof(int8_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(device_buf.d_query_lengths, host_buf.h_query_lengths, host_buf.num_pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(device_buf.d_target_lengths, host_buf.h_target_lengths, host_buf.num_pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(device_buf.d_query_offsets, host_buf.h_query_offsets, host_buf.num_pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(device_buf.d_target_offsets, host_buf.h_target_offsets, host_buf.num_pairs * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaEventRecord(ev_h2d_end, 0));

        // 2. Kernel Execution (Synchronous to default stream)
        launchSWKernel(device_buf, static_cast<int32_t>(host_buf.num_pairs), 0);
        CHECK_CUDA(cudaEventRecord(ev_kern_end, 0));
        CHECK_CUDA(cudaDeviceSynchronize());

        // 3. Device to Host Transfer (Synchronous)
        CHECK_CUDA(cudaMemcpy(host_buf.h_alignment_scores, device_buf.d_alignment_scores, host_buf.num_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaEventRecord(ev_d2h_end, 0));
        CHECK_CUDA(cudaEventSynchronize(ev_d2h_end));

        float h2d_ms = 0.0f, kern_ms = 0.0f, d2h_ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&h2d_ms, ev_start, ev_h2d_end));
        CHECK_CUDA(cudaEventElapsedTime(&kern_ms, ev_h2d_end, ev_kern_end));
        CHECK_CUDA(cudaEventElapsedTime(&d2h_ms, ev_kern_end, ev_d2h_end));

        timing.transfer_time_ms += static_cast<double>(h2d_ms) + static_cast<double>(d2h_ms);
        timing.kernel_time_ms += static_cast<double>(kern_ms);

        size_t dst_offset = static_cast<size_t>(b) * ds.batch_size;
        std::memcpy(scores_out.data() + dst_offset, host_buf.h_alignment_scores, host_buf.num_pairs * sizeof(int32_t));
    }

    auto wall_end = std::chrono::high_resolution_clock::now();
    timing.latency_ms = std::chrono::duration<double, std::milli>(wall_end - wall_start).count();

    CHECK_CUDA(cudaEventDestroy(ev_start));
    CHECK_CUDA(cudaEventDestroy(ev_h2d_end));
    CHECK_CUDA(cudaEventDestroy(ev_kern_end));
    CHECK_CUDA(cudaEventDestroy(ev_d2h_end));

    return timing;
}
