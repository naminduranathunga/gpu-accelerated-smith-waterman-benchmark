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
    CHECK_CUDA(cudaEventDestroy(buf.h2d_start_event));
    CHECK_CUDA(cudaEventDestroy(buf.kernel_start_event));
    CHECK_CUDA(cudaEventDestroy(buf.d2h_finished_event));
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

namespace {
template <typename SeqBuf>
void packBatchImpl(const SequenceDataset& ds, size_t batch_idx,
                   int8_t* dst_q, int8_t* dst_t,
                   int32_t* dst_q_len, int32_t* dst_t_len,
                   int32_t* dst_q_off, int32_t* dst_t_off,
                   SeqBuf& out_meta) {
    size_t start_pair = batch_idx * ds.batch_size;
    size_t end_pair = std::min(start_pair + ds.batch_size, ds.total_pairs);
    size_t count = end_pair - start_pair;

    int32_t q_cursor = 0;
    int32_t t_cursor = 0;

    for (size_t idx = 0; idx < count; ++idx) {
        size_t pair_id = start_pair + idx;
        size_t q_id = pair_id / ds.num_targets;
        size_t t_id = pair_id % ds.num_targets;

        int32_t ql = ds.q_len[q_id];
        int32_t tl = ds.t_len[t_id];
        int64_t qo = ds.q_off[q_id];
        int64_t to = ds.t_off[t_id];

        std::memcpy(dst_q + q_cursor, ds.q_data + qo, static_cast<size_t>(ql) * sizeof(int8_t));
        std::memcpy(dst_t + t_cursor, ds.t_data + to, static_cast<size_t>(tl) * sizeof(int8_t));

        dst_q_len[idx] = ql;
        dst_t_len[idx] = tl;
        dst_q_off[idx] = q_cursor;
        dst_t_off[idx] = t_cursor;

        q_cursor += ql;
        t_cursor += tl;
    }

    out_meta.num_pairs = count;
    out_meta.total_query_elements = static_cast<size_t>(q_cursor);
    out_meta.total_target_elements = static_cast<size_t>(t_cursor);
}
} // namespace

void packBatchHost(const SequenceDataset& ds, size_t batch_idx, HostBuffer& hb) {
    packBatchImpl(ds, batch_idx,
                  hb.h_queries, hb.h_targets,
                  hb.h_query_lengths, hb.h_target_lengths,
                  hb.h_query_offsets, hb.h_target_offsets,
                  hb);
}

void packBatchUnified(const SequenceDataset& ds, size_t batch_idx, UnifiedBuffer& ub) {
    packBatchImpl(ds, batch_idx,
                  ub.queries, ub.targets,
                  ub.query_lengths, ub.target_lengths,
                  ub.query_offsets, ub.target_offsets,
                  ub);
}

void copyBatchH2DAsync(const HostBuffer& hb, StreamBuffer& db) {
    CHECK_CUDA(cudaMemcpyAsync(db.d_queries, hb.h_queries, hb.total_query_elements * sizeof(int8_t), cudaMemcpyHostToDevice, db.stream));
    CHECK_CUDA(cudaMemcpyAsync(db.d_targets, hb.h_targets, hb.total_target_elements * sizeof(int8_t), cudaMemcpyHostToDevice, db.stream));
    CHECK_CUDA(cudaMemcpyAsync(db.d_query_lengths, hb.h_query_lengths, hb.num_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, db.stream));
    CHECK_CUDA(cudaMemcpyAsync(db.d_target_lengths, hb.h_target_lengths, hb.num_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, db.stream));
    CHECK_CUDA(cudaMemcpyAsync(db.d_query_offsets, hb.h_query_offsets, hb.num_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, db.stream));
    CHECK_CUDA(cudaMemcpyAsync(db.d_target_offsets, hb.h_target_offsets, hb.num_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, db.stream));
}

void copyBatchD2HAsync(HostBuffer& hb, StreamBuffer& db) {
    CHECK_CUDA(cudaMemcpyAsync(hb.h_alignment_scores, db.d_alignment_scores, hb.num_pairs * sizeof(int32_t), cudaMemcpyDeviceToHost, db.stream));
}

void launchSWKernel(StreamBuffer& db, int32_t num_pairs, cudaStream_t stream) {
    int threads_per_block = 256;
    int warps_per_block = threads_per_block / 32;
    int blocks = (num_pairs + warps_per_block - 1) / warps_per_block;

    smithWatermanWarpKernel<<<blocks, threads_per_block, 0, stream>>>(
        db.d_queries, db.d_targets,
        db.d_query_lengths, db.d_target_lengths,
        db.d_query_offsets, db.d_target_offsets,
        db.d_alignment_scores, num_pairs
    );
    CHECK_CUDA(cudaGetLastError());
}

namespace {
void finalizeSlot(const SequenceDataset& ds,
                  const HostBuffer& hb,
                  StreamBuffer& db,
                  size_t batch_idx,
                  BenchmarkTiming& timing,
                  std::vector<int32_t>& scores_out) {
    CHECK_CUDA(cudaEventSynchronize(db.d2h_finished_event));

    float h2d_ms = 0.0f, kern_ms = 0.0f, d2h_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&h2d_ms, db.h2d_start_event, db.kernel_start_event));
    CHECK_CUDA(cudaEventElapsedTime(&kern_ms, db.kernel_start_event, db.compute_finished_event));
    CHECK_CUDA(cudaEventElapsedTime(&d2h_ms, db.compute_finished_event, db.d2h_finished_event));

    timing.transfer_time_ms += static_cast<double>(h2d_ms) + static_cast<double>(d2h_ms);
    timing.kernel_time_ms += static_cast<double>(kern_ms);

    size_t dst_offset = batch_idx * ds.batch_size;
    std::memcpy(scores_out.data() + dst_offset, hb.h_alignment_scores, hb.num_pairs * sizeof(int32_t));
}
} // namespace

BenchmarkTiming runPipelinedRing(const SequenceDataset& ds,
                                 HostBuffer* host_bufs,
                                 StreamBuffer* device_bufs,
                                 int num_batches,
                                 int pool_size,
                                 std::vector<int32_t>& scores_out) {
    BenchmarkTiming timing;
    scores_out.assign(ds.total_pairs, 0);

    std::vector<size_t> slot_batch_idx(pool_size, 0);
    std::vector<bool> slot_active(pool_size, false);

    auto wall_start = std::chrono::high_resolution_clock::now();

    for (int b = 0; b < num_batches; ++b) {
        int slot = b % pool_size;
        HostBuffer& hb = host_bufs[slot];
        StreamBuffer& db = device_bufs[slot];

        if (slot_active[slot]) {
            finalizeSlot(ds, hb, db, slot_batch_idx[slot], timing, scores_out);
        }

        packBatchHost(ds, static_cast<size_t>(b), hb);

        CHECK_CUDA(cudaEventRecord(db.h2d_start_event, db.stream));
        copyBatchH2DAsync(hb, db);

        CHECK_CUDA(cudaEventRecord(db.kernel_start_event, db.stream));
        launchSWKernel(db, static_cast<int32_t>(hb.num_pairs), db.stream);

        CHECK_CUDA(cudaEventRecord(db.compute_finished_event, db.stream));
        copyBatchD2HAsync(hb, db);
        CHECK_CUDA(cudaEventRecord(db.d2h_finished_event, db.stream));

        slot_batch_idx[slot] = static_cast<size_t>(b);
        slot_active[slot] = true;
    }

    for (int slot = 0; slot < pool_size; ++slot) {
        if (slot_active[slot]) {
            finalizeSlot(ds, host_bufs[slot], device_bufs[slot], slot_batch_idx[slot], timing, scores_out);
        }
    }

    auto wall_end = std::chrono::high_resolution_clock::now();
    timing.latency_ms = std::chrono::duration<double, std::milli>(wall_end - wall_start).count();
    return timing;
}
