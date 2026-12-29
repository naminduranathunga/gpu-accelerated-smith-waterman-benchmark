#include "stream_buffer.cuh"

// Technique 4: Circular Buffer Execution (ring of N buffers, default 4)
BenchmarkTiming run_circular_buffer(const SequenceDataset& ds,
                                    HostBuffer* host_bufs,
                                    StreamBuffer* device_bufs,
                                    int num_batches,
                                    std::vector<int32_t>& scores_out,
                                    int ring_size = 4) {
    return runPipelinedRing(ds, host_bufs, device_bufs, num_batches, ring_size, scores_out);
}
