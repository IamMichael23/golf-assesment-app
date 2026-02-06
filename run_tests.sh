#!/bin/bash
# Run Golf Swing Analysis Tests

set -e

echo "🏌️ Golf Swing Analysis - Running Unit Tests"
echo "============================================"

# Navigate to project directory
cd "$(dirname "$0")"

# Install dependencies if needed
if ! python3 -c "import pytest" 2>/dev/null; then
    echo "Installing pytest..."
    pip install pytest pytest-cov
fi

if ! python3 -c "import numpy" 2>/dev/null; then
    echo "Installing numpy..."
    pip install numpy
fi

if ! python3 -c "import scipy" 2>/dev/null; then
    echo "Installing scipy..."
    pip install scipy
fi

if ! python3 -c "import cv2" 2>/dev/null; then
    echo "Installing opencv..."
    pip install opencv-python
fi

echo ""
echo "Running tests..."
echo ""

# Run all tests
python3 -m pytest tests/ -v --tb=short

echo ""
echo "✅ All tests completed!"
