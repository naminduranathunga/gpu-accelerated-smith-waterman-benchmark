#include "stream_buffer.cuh"

extern __global__ void smithWatermanWarpKernel(
    const int8_t* queries, const int8_t* targets,
    const int32_t* q_lengths, const int32_t* t_lengths,
    const int32_t* q_offsets, const int32_t* t_offsets,
    int32_t* alignment_scores, int32_t num_pairs
);

// Technique 2: Dual Buffer Pipelining
void run_dual_buffer(HostBuffer* host_bufs, StreamBuffer* device_bufs, int num_batches) {
    const int num_buffers = 2;
    
    for (int i = 0; i < num_batches + num_buffers - 1; ++i) {
        int stream_idx = i % num_buffers;
        
        // Asynchronous Memory Copy H2D
        if (i < num_batches) {
            HostBuffer& hb = host_bufs[i];
            StreamBuffer& db = device_bufs[stream_idx];
            
            CHECK_CUDA(cudaMemcpyAsync(db.d_queries, hb.h_queries, hb.total_query_elements * sizeof(int8_t), cudaMemcpyHostToDevice, db.stream));
            CHECK_CUDA(cudaMemcpyAsync(db.d_targets, hb.h_targets, hb.total_target_elements * sizeof(int8_t), cudaMemcpyHostToDevice, db.stream));
            CHECK_CUDA(cudaMemcpyAsync(db.d_query_lengths, hb.h_query_lengths, hb.num_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, db.stream));
            CHECK_CUDA(cudaMemcpyAsync(db.d_target_lengths, hb.h_target_lengths, hb.num_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, db.stream));
            CHECK_CUDA(cudaMemcpyAsync(db.d_query_offsets, hb.h_query_offsets, hb.num_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, db.stream));
            CHECK_CUDA(cudaMemcpyAsync(db.d_target_offsets, hb.h_target_offsets, hb.num_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, db.stream));
            
            // Kernel Launch
            int threads_per_block = 256;
            int warps_per_block = threads_per_block / 32;
            int blocks = (hb.num_pairs + warps_per_block - 1) / warps_per_block;
            
            smithWatermanWarpKernel<<<blocks, threads_per_block, 0, db.stream>>>(
                db.d_queries, db.d_targets,
                db.d_query_lengths, db.d_target_lengths,
                db.d_query_offsets, db.d_target_offsets,
                db.d_alignment_scores, hb.num_pairs
            );
            
            CHECK_CUDA(cudaEventRecord(db.compute_finished_event, db.stream));
        }

        // Asynchronous Memory Copy D2H (Delay by 1 step)
        int d2h_batch_idx = i - 1;
        if (d2h_batch_idx >= 0 && d2h_batch_idx < num_batches) {
            int d2h_stream_idx = d2h_batch_idx % num_buffers;
            HostBuffer& hb = host_bufs[d2h_batch_idx];
            StreamBuffer& db = device_bufs[d2h_stream_idx];
            
            // Don't copy back until kernel finishes
            CHECK_CUDA(cudaStreamWaitEvent(db.stream, db.compute_finished_event, 0));
            CHECK_CUDA(cudaMemcpyAsync(hb.h_alignment_scores, db.d_alignment_scores, hb.num_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost, db.stream));
        }
    }
    
    CHECK_CUDA(cudaDeviceSynchronize());
}
