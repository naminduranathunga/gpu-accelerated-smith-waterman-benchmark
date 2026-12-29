#include "stream_buffer.cuh"
#include "metrics.h"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

// Declarations for runners
BenchmarkTiming run_sync(const SequenceDataset& ds, HostBuffer& host_buf, StreamBuffer& device_buf, int num_batches, std::vector<int32_t>& scores_out);
BenchmarkTiming run_dual_buffer(const SequenceDataset& ds, HostBuffer* host_bufs, StreamBuffer* device_bufs, int num_batches, std::vector<int32_t>& scores_out);
BenchmarkTiming run_triple_buffer(const SequenceDataset& ds, HostBuffer* host_bufs, StreamBuffer* device_bufs, int num_batches, std::vector<int32_t>& scores_out);
BenchmarkTiming run_circular_buffer(const SequenceDataset& ds, HostBuffer* host_bufs, StreamBuffer* device_bufs, int num_batches, std::vector<int32_t>& scores_out, int ring_size = 4);
BenchmarkTiming run_unified(const SequenceDataset& ds, UnifiedBuffer& ubuf, int num_batches, std::vector<int32_t>& scores_out);

// Utility to read binary files
template <typename T>
std::vector<T> read_bin(const std::string& filepath) {
    std::ifstream file(filepath, std::ios::binary | std::ios::ate);
    if (!file) {
        std::cerr << "Failed to open " << filepath << std::endl;
        std::exit(1);
    }
    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<T> buffer(static_cast<size_t>(size) / sizeof(T));
    if (size == 0 || file.read(reinterpret_cast<char*>(buffer.data()), size)) {
        return buffer;
    }
    std::cerr << "Failed to read " << filepath << std::endl;
    std::exit(1);
}

// CPU reference Smith-Waterman for sanity checking pair 0 (clamped to <= 32 query bases to match warp kernel)
static int32_t cpu_sw_reference(const int8_t* q, int32_t q_len, const int8_t* t, int32_t t_len) {
    int32_t eff_q = std::min<int32_t>(q_len, 32);
    if (eff_q <= 0 || t_len <= 0) return 0;

    std::vector<int32_t> prev(static_cast<size_t>(t_len) + 1, 0);
    std::vector<int32_t> curr(static_cast<size_t>(t_len) + 1, 0);
    int32_t best = 0;

    for (int32_t i = 1; i <= eff_q; ++i) {
        curr[0] = 0;
        for (int32_t j = 1; j <= t_len; ++j) {
            int8_t qc = q[i - 1];
            int8_t tc = t[j - 1];
            int32_t sub = (qc == 4 || tc == 4) ? -1 : ((qc == tc) ? 2 : -1);
            int32_t val = std::max({0, prev[j - 1] + sub, prev[j] - 1, curr[j - 1] - 1});
            curr[j] = val;
            best = std::max(best, val);
        }
        std::swap(prev, curr);
    }
    return best;
}

static void verify_scores(const std::string& name,
                          const std::vector<int32_t>& ref,
                          const std::vector<int32_t>& cand) {
    if (ref.size() != cand.size()) {
        std::cerr << "[VERIFY] " << name << " size mismatch (" << cand.size() << " vs " << ref.size() << ")\n";
        return;
    }
    size_t mismatches = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (ref[i] != cand[i]) {
            if (mismatches < 5) {
                std::cerr << "[VERIFY] " << name << " mismatch at pair " << i
                          << ": got " << cand[i] << ", expected " << ref[i] << "\n";
            }
            ++mismatches;
        }
    }
    if (mismatches == 0) {
        std::cout << "[VERIFY] " << name << ": PASS (" << ref.size() << " pairs match)\n";
    } else {
        std::cerr << "[VERIFY] " << name << ": FAIL (" << mismatches << " mismatches)\n";
    }
}

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage: ./sw_benchmark <query_prefix> <target_prefix> <output_csv>\n";
        return 1;
    }

    std::string query_prefix = argv[1];
    std::string target_prefix = argv[2];
    std::string out_csv = argv[3];

    std::cout << "Loading data...\n";
    auto q_data = read_bin<int8_t>(query_prefix + "_data.bin");
    auto q_len = read_bin<int32_t>(query_prefix + "_lengths.bin");
    auto q_off = read_bin<int64_t>(query_prefix + "_offsets.bin");

    auto t_data = read_bin<int8_t>(target_prefix + "_data.bin");
    auto t_len = read_bin<int32_t>(target_prefix + "_lengths.bin");
    auto t_off = read_bin<int64_t>(target_prefix + "_offsets.bin");

    if (q_len.empty() || t_len.empty() || q_len.size() != q_off.size() || t_len.size() != t_off.size()) {
        std::cerr << "Invalid or empty sequence metadata.\n";
        return 1;
    }

    size_t num_queries = q_len.size();
    size_t num_targets = t_len.size();
    size_t total_pairs = num_queries * num_targets;
    std::cout << "Total Pairs to Compute: " << total_pairs << "\n";

    bool has_long_query = false;
    for (int32_t len : q_len) {
        if (len > 32) {
            has_long_query = true;
            break;
        }
    }
    if (has_long_query) {
        std::cout << "Note: One or more queries exceed 32 bp; warp kernel evaluates the first 32 bases.\n";
    }

    const size_t BATCH_SIZE = 1000;
    int num_batches = static_cast<int>((total_pairs + BATCH_SIZE - 1) / BATCH_SIZE);

    SequenceDataset ds{
        q_data.data(), q_len.data(), q_off.data(), num_queries,
        t_data.data(), t_len.data(), t_off.data(), num_targets,
        total_pairs, BATCH_SIZE
    };

    // Compute max per-batch element counts and total DP cells for GCUPS
    size_t max_batch_pairs = std::min(BATCH_SIZE, total_pairs);
    size_t max_q_elems = 0;
    size_t max_t_elems = 0;
    size_t total_cells = 0;

    for (int b = 0; b < num_batches; ++b) {
        size_t start_pair = static_cast<size_t>(b) * BATCH_SIZE;
        size_t end_pair = std::min(start_pair + BATCH_SIZE, total_pairs);
        size_t batch_q = 0;
        size_t batch_t = 0;
        for (size_t p = start_pair; p < end_pair; ++p) {
            size_t q_id = p / num_targets;
            size_t t_id = p % num_targets;
            int32_t ql = q_len[q_id];
            int32_t tl = t_len[t_id];
            batch_q += static_cast<size_t>(ql);
            batch_t += static_cast<size_t>(tl);
            total_cells += static_cast<size_t>(std::min<int32_t>(ql, 32)) * static_cast<size_t>(tl);
        }
        max_q_elems = std::max(max_q_elems, batch_q);
        max_t_elems = std::max(max_t_elems, batch_t);
    }

    // Allocate reusable buffer pools (max 4 for Circular)
    const int MAX_POOL = 4;
    HostBuffer host_pool[MAX_POOL];
    StreamBuffer device_pool[MAX_POOL];
    for (int i = 0; i < MAX_POOL; ++i) {
        allocateHostPinnedBuffer(host_pool[i], max_batch_pairs, max_q_elems, max_t_elems);
        allocateDeviceBuffer(device_pool[i], max_batch_pairs, max_q_elems, max_t_elems);
    }

    UnifiedBuffer ubuf;
    allocateUnifiedBuffer(ubuf, max_batch_pairs, max_q_elems, max_t_elems);

    std::ofstream out_file(out_csv);
    if (!out_file) {
        std::cerr << "Failed to open output CSV: " << out_csv << std::endl;
        return 1;
    }
    out_file << "Technique,TransferTime_ms,KernelTime_ms,Latency_ms,Throughput_GCUPS\n";

    std::cout << "Starting Benchmarks (" << num_batches << " batch(es), " << total_cells << " DP cells)...\n";

    auto record_result = [&](const std::string& name, const BenchmarkTiming& t) {
        double gcups = compute_throughput_gcups(total_cells, t.kernel_time_ms);
        write_metric_row(out_file, name, t.transfer_time_ms, t.kernel_time_ms, t.latency_ms, gcups);
        std::cout << name
                  << " | Transfer: " << t.transfer_time_ms << " ms"
                  << " | Kernel: " << t.kernel_time_ms << " ms"
                  << " | Latency: " << t.latency_ms << " ms"
                  << " | Throughput: " << gcups << " GCUPS\n";
    };

    std::vector<int32_t> sync_scores, dual_scores, triple_scores, circular_scores, unified_scores;

    BenchmarkTiming t_sync = run_sync(ds, host_pool[0], device_pool[0], num_batches, sync_scores);
    record_result("Synchronous", t_sync);

    int32_t cpu_p0 = cpu_sw_reference(q_data.data() + q_off[0], q_len[0], t_data.data() + t_off[0], t_len[0]);
    if (!sync_scores.empty() && sync_scores[0] == cpu_p0) {
        std::cout << "[VERIFY] Pair 0 matches CPU reference (score = " << cpu_p0 << ")\n";
    } else if (!sync_scores.empty()) {
        std::cerr << "[VERIFY] Pair 0 mismatch: GPU=" << sync_scores[0] << ", CPU=" << cpu_p0 << "\n";
    }

    BenchmarkTiming t_dual = run_dual_buffer(ds, host_pool, device_pool, num_batches, dual_scores);
    verify_scores("Dual-Buffer", sync_scores, dual_scores);
    record_result("Dual-Buffer", t_dual);

    BenchmarkTiming t_triple = run_triple_buffer(ds, host_pool, device_pool, num_batches, triple_scores);
    verify_scores("Triple-Buffer", sync_scores, triple_scores);
    record_result("Triple-Buffer", t_triple);

    BenchmarkTiming t_circular = run_circular_buffer(ds, host_pool, device_pool, num_batches, circular_scores, MAX_POOL);
    verify_scores("Circular", sync_scores, circular_scores);
    record_result("Circular", t_circular);

    BenchmarkTiming t_unified = run_unified(ds, ubuf, num_batches, unified_scores);
    verify_scores("Unified", sync_scores, unified_scores);
    record_result("Unified", t_unified);

    out_file.close();
    std::cout << "Done! Results written to " << out_csv << "\n";

    freeUnifiedBuffer(ubuf);
    for (int i = 0; i < MAX_POOL; ++i) {
        freeHostPinnedBuffer(host_pool[i]);
        freeDeviceBuffer(device_pool[i]);
    }

    return 0;
}
