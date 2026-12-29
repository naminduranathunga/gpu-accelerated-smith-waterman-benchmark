#include "stream_buffer.cuh"

// Technique 3: Triple Buffer Pipelining (pool of 3 HostBuffers + 3 StreamBuffers)
BenchmarkTiming run_triple_buffer(const SequenceDataset& ds,
                                  HostBuffer* host_bufs,
                                  StreamBuffer* device_bufs,
                                  int num_batches,
                                  std::vector<int32_t>& scores_out) {
    return runPipelinedRing(ds, host_bufs, device_bufs, num_batches, 3, scores_out);
}
