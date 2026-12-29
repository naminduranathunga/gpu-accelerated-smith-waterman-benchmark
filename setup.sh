#!/bin/bash

# Setup script for GPU Smith-Waterman Project

echo "Setting up GPU Smith-Waterman Project..."

# 1. Create necessary directories
echo "Creating directories..."
mkdir -p build data/raw data/processed static templates src include

# 2. Setup Python Virtual Environment (optional; falls back to system Python on Colab)
echo "Setting up Python virtual environment..."
if [ ! -d "venv" ]; then
    if ! python3 -m venv venv 2>/dev/null; then
        echo "Warning: python3-venv unavailable (common on Google Colab); using system Python."
        rm -rf venv
    fi
fi

if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
fi

# 3. Install Python Dependencies
echo "Installing Python dependencies..."
# Create a temporary requirements.txt
cat <<EOF > requirements.txt
flask
matplotlib
pandas
psutil
nvidia-ml-py
EOF

pip install -r requirements.txt
rm requirements.txt

# 4. Generate dummy FASTA data for testing if not present
echo "Checking for dummy FASTA data..."
if [ ! -f "data/raw/query_test.fasta" ]; then
    echo ">Query_1" > data/raw/query_test.fasta
    echo "ATCGATCGATCGATCGATCGATCGATCGATCGATCGATCG" >> data/raw/query_test.fasta
fi

if [ ! -f "data/raw/target_test.fasta" ]; then
    echo ">Target_1" > data/raw/target_test.fasta
    echo "ATCGATCGATCGATCGATCGATCGATCGATCGATCGATCG" >> data/raw/target_test.fasta
    echo ">Target_2" > data/raw/target_test.fasta
    echo "GCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTA" >> data/raw/target_test.fasta
fi

# 5. Build the CUDA Application
echo "Building the CUDA Application..."
cd build
cmake ..
make -j$(nproc)
cd ..

echo "Setup complete! Run ./start.sh to launch the web dashboard."
