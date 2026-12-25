import os
import subprocess
import time
import threading
from flask import Flask, render_template, jsonify, request
import pynvml
import pandas as pd
import json

app = Flask(__name__)

# Initialize NVML for GPU monitoring
try:
    pynvml.nvmlInit()
    gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    has_gpu = True
except Exception as e:
    print(f"Failed to initialize NVML: {e}")
    has_gpu = False

# Global state for benchmark execution
benchmark_running = False
benchmark_log = []

def run_benchmark_thread(query_prefix, target_prefix):
    global benchmark_running
    global benchmark_log
    
    benchmark_running = True
    benchmark_log = []
    
    out_csv = "data/processed/metrics.csv"
    cmd = f"./build/sw_benchmark {query_prefix} {target_prefix} {out_csv}"
    
    benchmark_log.append(f"Executing: {cmd}")
    
    try:
        process = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            benchmark_log.append(line.strip())
        process.wait()
        
        if process.returncode == 0:
            benchmark_log.append("Benchmark completed successfully.")
        else:
            benchmark_log.append(f"Benchmark failed with return code {process.returncode}.")
            
    except Exception as e:
        benchmark_log.append(f"Error running benchmark: {e}")
        
    benchmark_running = False

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/gpu_stats')
def get_gpu_stats():
    if not has_gpu:
        return jsonify({"error": "No GPU found"}), 500
        
    try:
        info = pynvml.nvmlDeviceGetMemoryInfo(gpu_handle)
        util = pynvml.nvmlDeviceGetUtilizationRates(gpu_handle)
        temp = pynvml.nvmlDeviceGetTemperature(gpu_handle, pynvml.NVML_TEMPERATURE_GPU)
        
        return jsonify({
            "memory_used_mb": info.used / 1024**2,
            "memory_free_mb": info.free / 1024**2,
            "memory_total_mb": info.total / 1024**2,
            "gpu_util_percent": util.gpu,
            "mem_util_percent": util.memory,
            "temperature_c": temp
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/run_benchmark', methods=['POST'])
def run_benchmark():
    global benchmark_running
    
    if benchmark_running:
        return jsonify({"status": "error", "message": "A benchmark is already running."}), 400
        
    data = request.json
    query = data.get('query_prefix', 'data/processed/query')
    target = data.get('target_prefix', 'data/processed/target')
    
    thread = threading.Thread(target=run_benchmark_thread, args=(query, target))
    thread.start()
    
    return jsonify({"status": "success", "message": "Benchmark started."})

@app.route('/api/benchmark_status')
def get_benchmark_status():
    return jsonify({
        "running": benchmark_running,
        "logs": benchmark_log[-20:] # Return last 20 lines
    })

@app.route('/api/metrics')
def get_metrics():
    csv_path = "data/processed/metrics.csv"
    if not os.path.exists(csv_path):
        return jsonify({"status": "error", "message": "No metrics data found. Run a benchmark first."}), 404
        
    try:
        df = pd.read_csv(csv_path)
        # Convert to dictionary format easily consumed by charting libraries
        data = {
            "techniques": df["Technique"].tolist(),
            "transfer_time": df["TransferTime_ms"].tolist(),
            "kernel_time": df["KernelTime_ms"].tolist(),
            "latency": df["Latency_ms"].tolist(),
            "throughput": df["Throughput_GCUPS"].tolist()
        }
        return jsonify({"status": "success", "data": data})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
