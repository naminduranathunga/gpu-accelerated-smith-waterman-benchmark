#ifndef METRICS_H
#define METRICS_H

#include <chrono>
#include <cstddef>
#include <fstream>
#include <string>

void write_metric_row(std::ofstream& out,
                      const std::string& technique,
                      double transfer_time_ms,
                      double kernel_time_ms,
                      double latency_ms,
                      double throughput_gcups);

double compute_throughput_gcups(size_t total_cells, double kernel_time_ms);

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

#endif
