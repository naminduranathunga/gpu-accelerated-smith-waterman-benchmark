#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <chrono>

// Metrics helper: writes a single row of benchmark results to a CSV file
void write_metric_row(std::ofstream& out,
                      const std::string& technique,
                      double transfer_time_ms,
                      double kernel_time_ms,
                      double latency_ms,
                      double throughput_gcups) {
    out << technique << ","
        << transfer_time_ms << ","
        << kernel_time_ms << ","
        << latency_ms << ","
        << throughput_gcups << "\n";
}

// Computes throughput in Giga Cell Updates Per Second (GCUPS)
// total_cells = sum of (query_len * target_len) for all pairs in the batch
double compute_throughput_gcups(size_t total_cells, double kernel_time_ms) {
    if (kernel_time_ms <= 0.0) return 0.0;
    double kernel_time_s = kernel_time_ms / 1000.0;
    return (static_cast<double>(total_cells) / 1e9) / kernel_time_s;
}

// Simple CPU-side timer utility
struct CpuTimer {
    std::chrono::high_resolution_clock::time_point start_time;

    void start() {
        start_time = std::chrono::high_resolution_clock::now();
    }

    double stop_ms() {
        auto end_time = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double, std::milli>(end_time - start_time).count();
    }
};
