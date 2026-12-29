#include "stream_buffer.cuh"

// Technique 2: Dual Buffer Pipelining (pool of 2 HostBuffers + 2 StreamBuffers)
BenchmarkTiming run_dual_buffer(const SequenceDataset& ds,
                                HostBuffer* host_bufs,
                                StreamBuffer* device_bufs,
                                int num_batches,
                                std::vector<int32_t>& scores_out) {
    return runPipelinedRing(ds, host_bufs, device_bufs, num_batches, 2, scores_out);
}
