#!/bin/bash

# Startscript for the GPU Smith-Waterman Web Dashboard

echo "Starting GPU Smith-Waterman Web Dashboard..."

# Activate virtual environment if present (Colab uses system Python)
if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
fi

# Run the Flask application
python3 app.py
