import os
import subprocess
import threading
from flask import Flask, render_template, jsonify, request
import pynvml
import pandas as pd

app = Flask(__name__)

# Initialize NVML for GPU monitoring
try:
    pynvml.nvmlInit()
    gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    has_gpu = True
except Exception as e:
    print(f"Failed to initialize NVML: {e}")
    has_gpu = False

# Thread-safe state for benchmark execution
benchmark_lock = threading.Lock()
benchmark_running = False
benchmark_log = []


def find_benchmark_binary():
    candidates = [
        os.path.join("build", "sw_benchmark"),
        os.path.join("build", "sw_benchmark.exe"),
        os.path.join("build", "Release", "sw_benchmark.exe"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return path
    return candidates[0]


def is_safe_prefix(value):
    if not isinstance(value, str) or not value or len(value) > 256:
        return False
    # Allow alphanumeric, slashes, underscores, hyphens, and dots (no '..', shell metacharacters, or null bytes)
    if "\x00" in value or ".." in value:
        return False
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_/-.")
    return all(ch in allowed for ch in value)


def append_log(message):
    with benchmark_lock:
        benchmark_log.append(message)


def run_benchmark_thread(query_prefix, target_prefix):
    global benchmark_running

    out_csv = os.path.join("data", "processed", "metrics.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    exe_path = find_benchmark_binary()

    if not os.path.isfile(exe_path):
        append_log(f"Error: Benchmark binary not found at '{exe_path}'. Build the project first.")
        with benchmark_lock:
            benchmark_running = False
        return

    cmd = [exe_path, query_prefix, target_prefix, out_csv]
    append_log(f"Executing: {' '.join(cmd)}")

    try:
        process = subprocess.Popen(
            cmd,
            shell=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if process.stdout is not None:
            for line in process.stdout:
                append_log(line.strip())
        process.wait()

        if process.returncode == 0:
            append_log("Benchmark completed successfully.")
        else:
            append_log(f"Benchmark failed with return code {process.returncode}.")
    except Exception as e:
        append_log(f"Error running benchmark: {e}")
    finally:
        with benchmark_lock:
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

    data = request.get_json(silent=True) or {}
    query = data.get('query_prefix', 'data/processed/query')
    target = data.get('target_prefix', 'data/processed/target')

    if not is_safe_prefix(query) or not is_safe_prefix(target):
        return jsonify({"status": "error", "message": "Invalid query_prefix or target_prefix."}), 400

    with benchmark_lock:
        if benchmark_running:
            return jsonify({"status": "error", "message": "A benchmark is already running."}), 400
        benchmark_running = True
        benchmark_log.clear()

    thread = threading.Thread(target=run_benchmark_thread, args=(query, target), daemon=True)
    thread.start()

    return jsonify({"status": "success", "message": "Benchmark started."})


@app.route('/api/benchmark_status')
def get_benchmark_status():
    with benchmark_lock:
        return jsonify({
            "running": benchmark_running,
            "logs": list(benchmark_log[-20:])
        })


@app.route('/api/metrics')
def get_metrics():
    csv_path = os.path.join("data", "processed", "metrics.csv")
    if not os.path.exists(csv_path):
        return jsonify({"status": "error", "message": "No metrics data found. Run a benchmark first."}), 404

    try:
        df = pd.read_csv(csv_path)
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
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)
