#!/usr/bin/env bash
set -euo pipefail

# Download and preprocess a public open-access nucleotide FASTA database
# for the GPU-Accelerated Smith-Waterman Benchmark.

DATASET="human"
CHUNKS=2
WINDOW=1024
NUM_QUERIES=20
MAX_TARGETS=50000
RAW_DIR="data/raw"
OUT_DIR="data/processed"

usage() {
    cat <<EOF
Usage: ./download_data.sh [OPTIONS]

Options:
  --dataset <name>   Public dataset to download (default: human)
                       1) ecoli    - E. coli K-12 CDS (~1.3 MB gz, ~4.5 MB raw; quick smoke test)
                       2) human    - Human GRCh38 Genome (~973 MB gz, ~3.1 GB raw)
                       3) bacteria - NCBI RefSeq Bacteria chunks (~1-5+ GB via --chunks)
                       4) nt       - NCBI BLAST nt.gz (~350 GB gz, >1 TB raw; large servers only)
  --chunks <N>       Number of release chunks for 'bacteria' (default: 2)
  --window <W>       Split target sequences into W-bp windows for GPU warp parallelism;
                     0 disables splitting (default: 1024)
  --queries <N>      Number of 32-bp query sequences to sample (default: 20)
  --targets <M>      Max target sequences to extract; 0 keeps all (default: 50000)
  --outd <DIR>       Output directory for preprocessed binaries (default: data/processed)
  -h, --help         Show this help message

Examples:
  ./download_data.sh --dataset ecoli --targets 0
  ./download_data.sh --dataset human --queries 20 --targets 50000 --window 1024
  ./download_data.sh --dataset bacteria --chunks 3 --queries 20 --targets 100000
  ./download_data.sh --dataset nt --queries 20 --targets 200000
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dataset)  DATASET="$2"; shift 2 ;;
        --chunks)   CHUNKS="$2"; shift 2 ;;
        --window)   WINDOW="$2"; shift 2 ;;
        --queries)  NUM_QUERIES="$2"; shift 2 ;;
        --targets)  MAX_TARGETS="$2"; shift 2 ;;
        --outd)     OUT_DIR="$2"; shift 2 ;;
        -h|--help)  usage; exit 0 ;;
        *)          echo "Unknown option: $1"; usage; exit 1 ;;
    esac
done

mkdir -p "$RAW_DIR" "$OUT_DIR"

download_file() {
    local url="$1"
    local dest="$2"
    if [[ -f "$dest" ]]; then
        echo "[SKIP] Already downloaded: $dest"
        return 0
    fi
    echo "[DOWNLOAD] $url -> $dest"
    if command -v curl >/dev/null 2>&1; then
        curl -fL --retry 3 --progress-bar "$url" -o "$dest"
    elif command -v wget >/dev/null 2>&1; then
        wget -q --show-progress "$url" -O "$dest"
    else
        echo "Error: Neither 'curl' nor 'wget' is installed." >&2
        exit 1
    fi
}

GZ_FILES=()

case "$DATASET" in
    ecoli)
        URL="https://ftp.ncbi.nlm.nih.gov/genomes/all/GCF/000/005/845/GCF_000005845.2_ASM584v2/GCF_000005845.2_ASM584v2_cds_from_genomic.fna.gz"
        DEST="$RAW_DIR/ecoli_cds.fna.gz"
        download_file "$URL" "$DEST"
        GZ_FILES+=("$DEST")
        ;;
    human)
        URL="https://ftp.ncbi.nlm.nih.gov/refseq/H_sapiens/annotation/GRCh38_latest/refseq_identifiers/GRCh38_latest_genomic.fna.gz"
        DEST="$RAW_DIR/GRCh38_latest_genomic.fna.gz"
        download_file "$URL" "$DEST"
        GZ_FILES+=("$DEST")
        ;;
    bacteria)
        BASE_URL="https://ftp.ncbi.nlm.nih.gov/refseq/release/bacteria"
        echo "[INDEX] Fetching chunk list from $BASE_URL/ ..."
        mapfile -t CHUNK_NAMES < <(
            curl -fsSL "$BASE_URL/" \
            | grep -oE 'bacteria\.[0-9]+\.1\.genomic\.fna\.gz' \
            | sort -u -t. -k2,2n \
            | head -n "$CHUNKS"
        )
        if [[ ${#CHUNK_NAMES[@]} -eq 0 ]]; then
            echo "Error: Could not list bacteria chunks from $BASE_URL/" >&2
            exit 1
        fi
        for fname in "${CHUNK_NAMES[@]}"; do
            DEST="$RAW_DIR/$fname"
            download_file "$BASE_URL/$fname" "$DEST"
            GZ_FILES+=("$DEST")
        done
        ;;
    nt)
        echo "[WARNING] NCBI 'nt.gz' is ~330-380 GB compressed (>1 TB uncompressed)."
        echo "          Ensure sufficient disk space before continuing."
        URL="https://ftp.ncbi.nlm.nih.gov/blast/db/FASTA/nt.gz"
        DEST="$RAW_DIR/nt.gz"
        download_file "$URL" "$DEST"
        GZ_FILES+=("$DEST")
        ;;
    *)
        echo "Error: Invalid --dataset '$DATASET'. Choose from: ecoli, human, bacteria, nt." >&2
        usage
        exit 1
        ;;
esac

TARGET_FASTA="$RAW_DIR/target_db.fasta"
QUERY_FASTA="$RAW_DIR/query_db.fasta"

echo "[PREPARE] Streaming FASTA into targets (window=${WINDOW}, max=${MAX_TARGETS}) and ${NUM_QUERIES} queries (32 bp)..."

python3 - "$WINDOW" "$NUM_QUERIES" "$MAX_TARGETS" "$TARGET_FASTA" "$QUERY_FASTA" "${GZ_FILES[@]}" <<'PYEOF'
import gzip
import sys

window = int(sys.argv[1])
num_queries = int(sys.argv[2])
max_targets = int(sys.argv[3])
target_out_path = sys.argv[4]
query_out_path = sys.argv[5]
gz_paths = sys.argv[6:]

target_count = 0
queries_collected = []

def emit_sequence(header, seq, f_tgt):
    global target_count
    if not seq:
        return False
    if window > 0 and len(seq) > window:
        for start in range(0, len(seq), window):
            chunk = seq[start:start + window]
            if len(chunk) < 32:
                continue
            if max_targets > 0 and target_count >= max_targets:
                return True
            target_count += 1
            f_tgt.write(f">Target_{target_count}\n{chunk}\n")
            if len(queries_collected) < num_queries and len(chunk) >= 32:
                queries_collected.append(chunk[:32])
    else:
        if max_targets > 0 and target_count >= max_targets:
            return True
        target_count += 1
        f_tgt.write(f"{header}\n{seq}\n")
        if len(queries_collected) < num_queries and len(seq) >= 32:
            queries_collected.append(seq[:32])
    return False

with open(target_out_path, "w") as f_tgt:
    done = False
    for gz_path in gz_paths:
        if done:
            break
        with gzip.open(gz_path, "rt", encoding="ascii", errors="ignore") as f_in:
            curr_header = None
            curr_seq = []
            for line in f_in:
                line = line.strip()
                if not line:
                    continue
                if line.startswith(">"):
                    if curr_header is not None:
                        done = emit_sequence(curr_header, "".join(curr_seq), f_tgt)
                        if done:
                            break
                    curr_header = line
                    curr_seq = []
                else:
                    curr_seq.append(line)
            if not done and curr_header is not None:
                done = emit_sequence(curr_header, "".join(curr_seq), f_tgt)

with open(query_out_path, "w") as f_q:
    for idx, q in enumerate(queries_collected, start=1):
        f_q.write(f">Query_{idx}\n{q}\n")

print(f"Prepared {target_count} target sequences and {len(queries_collected)} query sequences.")
PYEOF

echo "[PREPROCESS] Running preprocess_fasta.py..."
python3 preprocess_fasta.py \
    --query "$QUERY_FASTA" \
    --target "$TARGET_FASTA" \
    --outd "$OUT_DIR"

echo "[DONE] Preprocessed binaries are ready in '$OUT_DIR'."
echo "       Run: ./build/sw_benchmark $OUT_DIR/query $OUT_DIR/target $OUT_DIR/metrics.csv"
