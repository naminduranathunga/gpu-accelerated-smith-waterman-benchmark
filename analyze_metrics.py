import pandas as pd
import matplotlib.pyplot as plt
import argparse
import os

def analyze(csv_file, out_dir):
    if not os.path.exists(csv_file):
        print(f"Error: {csv_file} does not exist. Run the benchmark first.")
        return
        
    df = pd.read_csv(csv_file)
    os.makedirs(out_dir, exist_ok=True)
    
    # 1. Latency Comparison
    plt.figure(figsize=(10, 6))
    plt.bar(df['Technique'], df['Latency_ms'], color='coral')
    plt.title('End-to-End Latency Comparison')
    plt.ylabel('Latency (ms)')
    plt.xlabel('Memory Transfer Technique')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'latency_comparison.png'))
    plt.close()

    # 2. Throughput Comparison
    plt.figure(figsize=(10, 6))
    plt.bar(df['Technique'], df['Throughput_GCUPS'], color='mediumseagreen')
    plt.title('Throughput Comparison (Giga Cell Updates Per Second)')
    plt.ylabel('Throughput (GCUPS)')
    plt.xlabel('Memory Transfer Technique')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'throughput_comparison.png'))
    plt.close()
    
    # 3. Kernel vs Transfer Time vs End-to-End Latency (Grouped Bar Chart)
    # Grouped bars avoid implying Latency == Kernel + Transfer when async stages overlap
    x = range(len(df['Technique']))
    width = 0.25
    plt.figure(figsize=(10, 6))
    plt.bar([i - width for i in x], df['KernelTime_ms'], width=width, label='Kernel Execution', color='royalblue')
    plt.bar(x, df['TransferTime_ms'], width=width, label='Data Transfer (H2D + D2H)', color='lightsteelblue')
    plt.bar([i + width for i in x], df['Latency_ms'], width=width, label='End-to-End Latency', color='coral')
    plt.title('Execution Time Breakdown (Overlapped Pipelines)')
    plt.ylabel('Time (ms)')
    plt.xlabel('Memory Transfer Technique')
    plt.xticks(list(x), df['Technique'], rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'time_breakdown.png'))
    plt.close()

    print(f"Analysis complete. Plots saved to '{out_dir}'.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze SW Benchmark Metrics")
    parser.add_argument("--csv", type=str, default="data/processed/metrics.csv", help="Metrics CSV file")
    parser.add_argument("--out", type=str, default="data/processed", help="Output directory for plots")
    
    args = parser.parse_args()
    analyze(args.csv, args.out)
