# GPU-Accelerated Smith-Waterman Benchmark

Benchmark suite comparing five CUDA CPU↔GPU memory transfer strategies (**Synchronous**, **Dual-Buffer**, **Triple-Buffer**, **Circular Buffer**, and **Unified Memory**) for warp-level Smith-Waterman sequence alignment.

---

## 1. CUDA Architecture Configuration (`CMakeLists.txt`)

> [!IMPORTANT]
> `CMakeLists.txt` currently targets Maxwell GPUs (`set(CMAKE_CUDA_ARCHITECTURES 50 52)`).
> **Before compiling on a different Linux machine or Google Colab**, update `CMAKE_CUDA_ARCHITECTURES` in `CMakeLists.txt` to match your GPU's compute capability (or pass `-DCMAKE_CUDA_ARCHITECTURES=...` to `cmake`):

| GPU / Environment | Compute Capability | `CMAKE_CUDA_ARCHITECTURES` |
|---|---|---|
| GTX 970 / 980 (Maxwell) | `sm_50` / `sm_52` | `50;52` (default) |
| Tesla P100 (Pascal) | `sm_60` | `60` |
| Tesla T4 (Google Colab Free) | `sm_75` | `75` |
| NVIDIA A100 (Colab Pro) | `sm_80` | `80` |
| RTX 30xx / L4 (Ada/Ampere) | `sm_86` / `sm_89` | `86` / `89` |
| Auto-detect local GPU | native | `native` |

Example override without editing `CMakeLists.txt`:
```bash
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=75
cmake --build build -j$(nproc)
```

---

## 2. Quick Start (Linux / Google Colab)

### 1) Setup & Build
```bash
chmod +x setup.sh start.sh
./setup.sh
```

### 2) Preprocess FASTA Sequences
```bash
python3 preprocess_fasta.py \
  --query data/raw/query_test.fasta \
  --target data/raw/target_test.fasta \
  --outd data/processed
```
> **Note**: The warp-level kernel (`src/sw_kernel.cu`) assigns 1 thread per query base (max 32 bp per warp). Queries longer than 32 bp are evaluated on their first 32 bases.

### 3) Run the Benchmark CLI
```bash
./build/sw_benchmark data/processed/query data/processed/target data/processed/metrics.csv
```
This runs all 5 techniques, verifies that every async/unified runner matches the Synchronous baseline (and checks pair 0 against a CPU reference), and writes real timings to `data/processed/metrics.csv`.

### 4) Generate Analysis Plots
```bash
python3 analyze_metrics.py --csv data/processed/metrics.csv --out data/processed
```

### 5) Launch the Web Dashboard
```bash
./start.sh
# Open http://localhost:5000
```
