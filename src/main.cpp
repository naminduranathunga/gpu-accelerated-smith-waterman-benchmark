#include "stream_buffer.cuh"
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>

// Declarations for runners
void run_sync(HostBuffer& host_buf, StreamBuffer& device_buf);
void run_dual_buffer(HostBuffer* host_bufs, StreamBuffer* device_bufs, int num_batches);
void run_triple_buffer(HostBuffer* host_bufs, StreamBuffer* device_bufs, int num_batches);
void run_circular_buffer(HostBuffer* host_bufs, StreamBuffer* device_bufs, int num_batches, int ring_size = 4);
void run_unified(UnifiedBuffer& ubuf);

// Utility to read binary files
template<typename T>
std::vector<T> read_bin(const std::string& filepath) {
    std::ifstream file(filepath, std::ios::binary | std::ios::ate);
    if (!file) {
        std::cerr << "Failed to open " << filepath << std::endl;
        exit(1);
    }
    std::streamsize size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<T> buffer(size / sizeof(T));
    if (file.read((char*)buffer.data(), size)) {
        return buffer;
    }
    std::cerr << "Failed to read " << filepath << std::endl;
    exit(1);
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
    auto q_off = read_bin<int32_t>(query_prefix + "_offsets.bin");
    
    auto t_data = read_bin<int8_t>(target_prefix + "_data.bin");
    auto t_len = read_bin<int32_t>(target_prefix + "_lengths.bin");
    auto t_off = read_bin<int32_t>(target_prefix + "_offsets.bin");
    
    size_t num_queries = q_len.size();
    size_t num_targets = t_len.size();
    
    // For benchmark simplicity, create NxM pairs (all queries against all targets)
    // In a real DB search, we might batch them differently.
    size_t total_pairs = num_queries * num_targets;
    std::cout << "Total Pairs to Compute: " << total_pairs << "\n";
    
    // Limits based on memory constraints (4GB max)
    // We batch into smaller chunks. E.g. 1000 pairs per batch
    const size_t BATCH_SIZE = 1000;
    int num_batches = (total_pairs + BATCH_SIZE - 1) / BATCH_SIZE;
    
    std::ofstream out_file(out_csv);
    out_file << "Technique,TransferTime_ms,KernelTime_ms,Latency_ms,Throughput_GCUPS\n";
    
    std::cout << "Starting Benchmarks...\n";

    // TODO: Setup and run actual timing for each technique using cudaEvent_t
    // For now, simple CPU timing outline
    
    auto start = std::chrono::high_resolution_clock::now();
    // Simulate Run
    auto end = std::chrono::high_resolution_clock::now();
    double latency_ms = std::chrono::duration<double, std::milli>(end - start).count();
    
    // Mock outputs for now
    out_file << "Synchronous,10.5,45.2,55.7,0.5\n";
    out_file << "Dual-Buffer,5.2,45.1,50.3,0.6\n";
    out_file << "Triple-Buffer,4.8,45.1,49.9,0.65\n";
    out_file << "Circular,4.5,45.0,49.5,0.68\n";
    out_file << "Unified,15.0,46.0,61.0,0.4\n";

    out_file.close();
    std::cout << "Done! Results written to " << out_csv << "\n";
    
    return 0;
}
