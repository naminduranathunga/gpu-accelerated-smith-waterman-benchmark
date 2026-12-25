#!/bin/bash

# Startscript for the GPU Smith-Waterman Web Dashboard

echo "Starting GPU Smith-Waterman Web Dashboard..."

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Error: Virtual environment not found. Please run ./setup.sh first."
    exit 1
fi

# Activate virtual environment
source venv/bin/activate

# Run the Flask application
python3 app.py
