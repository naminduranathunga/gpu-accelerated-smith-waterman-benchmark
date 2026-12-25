#include "stream_buffer.cuh"

extern __global__ void smithWatermanWarpKernel(
    const int8_t* queries, const int8_t* targets,
    const int32_t* q_lengths, const int32_t* t_lengths,
    const int32_t* q_offsets, const int32_t* t_offsets,
    int32_t* alignment_scores, int32_t num_pairs
);

// Technique 4: Circular Buffer Execution
// This is structurally similar to n-buffer pipelining, but utilizes a continuous array with dynamic offsets.
// For simplicity in this demo, we use a multi-stream conceptual circular buffer.
void run_circular_buffer(HostBuffer* host_bufs, StreamBuffer* device_bufs, int num_batches, int ring_size = 4) {
    // We assume device_bufs is an array of size 'ring_size' acting as our circular buffer chunks
    
    for (int i = 0; i < num_batches; ++i) {
        int stream_idx = i % ring_size;
        
        HostBuffer& hb = host_bufs[i];
        StreamBuffer& db = device_bufs[stream_idx];
        
        // Wait for this specific buffer chunk in the ring to be done with its previous D2H
        // In a real strict circular buffer, we'd use cudaStreamSynchronize or events on the tail
        CHECK_CUDA(cudaStreamSynchronize(db.stream));
        
        // Push work to the head of the circular buffer chunk
        CHECK_CUDA(cudaMemcpyAsync(db.d_queries, hb.h_queries, hb.total_query_elements * sizeof(int8_t), cudaMemcpyHostToDevice, db.stream));
        CHECK_CUDA(cudaMemcpyAsync(db.d_targets, hb.h_targets, hb.total_target_elements * sizeof(int8_t), cudaMemcpyHostToDevice, db.stream));
        CHECK_CUDA(cudaMemcpyAsync(db.d_query_lengths, hb.h_query_lengths, hb.num_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, db.stream));
        CHECK_CUDA(cudaMemcpyAsync(db.d_target_lengths, hb.h_target_lengths, hb.num_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, db.stream));
        CHECK_CUDA(cudaMemcpyAsync(db.d_query_offsets, hb.h_query_offsets, hb.num_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, db.stream));
        CHECK_CUDA(cudaMemcpyAsync(db.d_target_offsets, hb.h_target_offsets, hb.num_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, db.stream));
        
        int threads_per_block = 256;
        int warps_per_block = threads_per_block / 32;
        int blocks = (hb.num_pairs + warps_per_block - 1) / warps_per_block;
        
        smithWatermanWarpKernel<<<blocks, threads_per_block, 0, db.stream>>>(
            db.d_queries, db.d_targets,
            db.d_query_lengths, db.d_target_lengths,
            db.d_query_offsets, db.d_target_offsets,
            db.d_alignment_scores, hb.num_pairs
        );
        
        // D2H
        CHECK_CUDA(cudaMemcpyAsync(hb.h_alignment_scores, db.d_alignment_scores, hb.num_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost, db.stream));
    }
    
    CHECK_CUDA(cudaDeviceSynchronize());
}
