"""
Preprocess FASTA files for GPU Smith-Waterman algorithm.
The goal is to encode the sequences into a binary format suitable for GPU processing, while also storing metadata about the sequences.

Usage: 
    python3 preprocess_fasta.py --query data/raw/query_test.fasta --target data/raw/target_test.fasta --outd data/processed
"""

import argparse
import os
import sys
import numpy as np

def set_memory_limit(limit_gb=15):
    """Set a maximum memory usage limit (POSIX only)."""
    if sys.platform == "win32":
        return
    import resource
    limit_bytes = int(limit_gb * 1024 * 1024 * 1024)
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, hard))

# Encoding mapping: A=0, C=1, G=2, T=3, N=4
ENCODING_MAP = {
    'A': 0, 'a': 0,
    'C': 1, 'c': 1,
    'G': 2, 'g': 2,
    'T': 3, 't': 3,
    'U': 3, 'u': 3, # Treat U as T
    'N': 4, 'n': 4
}
DEFAULT_ENCODING = 4 # N

def process_fasta_streaming(file_path, output_dir, prefix):
    print(f"Processing {prefix} sequences from {file_path}...")
    os.makedirs(output_dir, exist_ok=True)
    
    data_path = os.path.join(output_dir, f"{prefix}_data.bin")
    lengths_path = os.path.join(output_dir, f"{prefix}_lengths.bin")
    offsets_path = os.path.join(output_dir, f"{prefix}_offsets.bin")
    meta_path = os.path.join(output_dir, f"{prefix}_meta.txt")

    num_sequences = 0
    total_elements = 0
    
    with open(file_path, 'r') as f_in, \
         open(data_path, 'wb') as f_data, \
         open(lengths_path, 'wb') as f_lengths, \
         open(offsets_path, 'wb') as f_offsets:
         
        current_seq_len = 0
        current_offset = 0
        
        for line in f_in:
            line = line.strip()
            if not line:
                continue
                
            if line.startswith('>'):
                if current_seq_len > 0:
                    f_lengths.write(np.array([current_seq_len], dtype=np.int32).tobytes())
                    f_offsets.write(np.array([current_offset], dtype=np.int64).tobytes())
                    num_sequences += 1
                    total_elements += current_seq_len
                    current_offset += current_seq_len
                    current_seq_len = 0
            else:
                encoded = np.array([ENCODING_MAP.get(c, DEFAULT_ENCODING) for c in (line)], dtype=np.int8)
                f_data.write(encoded.tobytes())
                current_seq_len += len(encoded)

        if current_seq_len > 0:
            f_lengths.write(np.array([current_seq_len], dtype=np.int32).tobytes())
            f_offsets.write(np.array([current_offset], dtype=np.int64).tobytes())
            num_sequences += 1
            total_elements += current_seq_len

    with open(meta_path, 'w') as f_meta:
        f_meta.write(f"num_sequences:{num_sequences}\n")
        f_meta.write(f"total_elements:{total_elements}\n")
        
    print(f"Found {num_sequences} {prefix} sequences. Total elements: {total_elements}")
    return num_sequences

def process(query_file, target_file, output_dir):
    process_fasta_streaming(query_file, output_dir, "query")
    process_fasta_streaming(target_file, output_dir, "target")
    print("Preprocessing complete!")

if __name__ == "__main__":
    # Enforce maximum memory usage limit of 8GB
    set_memory_limit(8)

    parser = argparse.ArgumentParser(description="Preprocess FASTA files for GPU Smith-Waterman")
    parser.add_argument("--query", type=str, required=True, help="Path to query FASTA file")
    parser.add_argument("--target", type=str, required=True, help="Path to target FASTA/database file")
    parser.add_argument("--outd", type=str, default="data/processed", help="Output directory for binary files")
    
    args = parser.parse_args()
    process(args.query, args.target, args.outd)
# python3 preprocess_fasta.py --query data/raw/query_test.fasta --target data/raw/target_test.fasta --outd data/processed