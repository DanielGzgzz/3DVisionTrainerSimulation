#!/bin/bash

# Exit on any failure
set -e

# Required to run pyrender in headless environments
export PYOPENGL_PLATFORM=egl

echo "======================================================"
echo "    3D Object ML Training Pipeline Setup and Runner   "
echo "======================================================"

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "Error: Python3 could not be found. Please install Python3."
    exit 1
fi

VENV_DIR="venv"
if [ ! -d "$VENV_DIR" ]; then
    echo "[1/4] Creating a clean Python virtual environment in '$VENV_DIR'..."
    python3 -m venv $VENV_DIR
else
    echo "[1/4] Virtual environment '$VENV_DIR' already exists."
fi

# Activate virtual environment
echo "[2/4] Activating virtual environment..."
source $VENV_DIR/bin/activate

# Install requirements
echo "[3/4] Installing/Upgrading required packages from requirements.txt..."
pip install --upgrade pip
pip install -r requirements.txt

# Create necessary data directories if they don't exist
echo "[4/4] Setting up required directories..."
mkdir -p data/images data/labels models runs

echo "======================================================"
echo "                   Setup Complete                     "
echo "======================================================"
echo ""
echo "Please select an action to perform:"
echo "1) Run the Full Pipeline Test (Generate data, train model, export to ONNX, run inference)"
echo "2) Run the Proof of Concept (PoC) Evaluator (Trains and compares against Human Survey Baselines)"
echo "3) Enter the virtual environment shell to run scripts manually"
echo "4) Exit"
echo ""

read -p "Enter choice [1-4]: " choice

case $choice in
    1)
        echo "Running Full Pipeline..."
        python3 run_pipeline.py
        ;;
    2)
        echo "Running Proof of Concept Evaluator..."
        python3 src/poc_evaluator.py
        echo "Check 'poc_report.md' for the results!"
        ;;
    3)
        echo "Entering virtual environment shell. You can run python scripts from here. Type 'exit' to leave."
        bash --rcfile <(echo '. ~/.bashrc; . venv/bin/activate')
        ;;
    4)
        echo "Exiting."
        exit 0
        ;;
    *)
        echo "Invalid choice. Exiting."
        exit 1
        ;;
esac
