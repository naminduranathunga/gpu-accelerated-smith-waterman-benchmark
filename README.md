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

### 2) Download & Preprocess a Public Genomic Database
Use `download_data.sh` to download and preprocess one of 4 public NCBI nucleotide datasets:

| `--dataset` | Source | Size | Best For |
|---|---|---|---|
| `ecoli` | *E. coli* K-12 CDS | ~1.3 MB `.gz` (~4.5 MB raw) | Quick smoke test |
| `human` | Human GRCh38 Genome | ~973 MB `.gz` (~3.1 GB raw) | Multi-GB Colab / workstation benchmark |
| `bacteria` | NCBI RefSeq Bacteria chunks | ~1–5+ GB (`--chunks N`) | Scalable multi-GB microbial benchmark |
| `nt` | NCBI BLAST `nt.gz` | ~350 GB `.gz` (>1 TB raw) | Large HPC servers only |

```bash
chmod +x download_data.sh

# Example 1: Human GRCh38 (~3.1 GB), 20 queries x 50,000 target windows (1M pairs)
./download_data.sh --dataset human --queries 20 --targets 50000 --window 1024

# Example 2: Multi-GB RefSeq Bacteria (3 chunks), 20 queries x 100,000 targets
./download_data.sh --dataset bacteria --chunks 3 --queries 20 --targets 100000

# Example 3: Quick E. coli smoke test
./download_data.sh --dataset ecoli --targets 0
```

Or preprocess your own custom FASTA files directly:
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
