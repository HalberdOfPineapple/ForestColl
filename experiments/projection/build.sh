#!/bin/bash
set -eu
mkdir -p bin
nvcc -O3 -arch=sm_90a -std=c++17 -shared -Xcompiler=-fPIC norm.cu -o bin/single.so
nvcc -O3 -arch=sm_90a -std=c++17 -shared -Xcompiler=-fPIC -DTWO_OUTPUTS norm.cu -o bin/dual.so
