#!/bin/bash
# ============================================
# ANNS Benchmark Runner
# Run from ann_final directory
# ============================================

RESULTS_DIR="05_report/results"
mkdir -p "$RESULTS_DIR"

echo "============================================"
echo "ANNS Algorithm Benchmark Suite"
echo "Results will be saved to $RESULTS_DIR"
echo "============================================"
echo ""

# ==========================================
# Phase 1: CPU Pure SIMD (no OpenMP)
# ==========================================
echo "=== Phase 1: CPU Pure SIMD ==="
cd 01_cpu_simd

echo "[1a] SIMD Flat Scan (Bruteforce)..."
./main_flat_simd.exe 2>&1 | tee "../$RESULTS_DIR/01a_simd_flat.txt"

echo "[1b] SIMD + SQ..."
./main_sq.exe 2>&1 | tee "../$RESULTS_DIR/01b_simd_sq.txt"

echo "[1c] SIMD + PQ (no OpenMP)..."
./main_pq.exe 2>&1 | tee "../$RESULTS_DIR/01c_simd_pq.txt"

echo "[1d] SIMD + IVF..."
./main_ivf.exe 2>&1 | tee "../$RESULTS_DIR/01d_simd_ivf.txt"

echo "[1e] SIMD + IVF + PQ..."
./main_ivf_pq.exe 2>&1 | tee "../$RESULTS_DIR/01e_simd_ivf_pq.txt"

echo "[1f] SIMD + HNSW..."
./main_hnsw.exe 2>&1 | tee "../$RESULTS_DIR/01f_simd_hnsw.txt"

echo "[1g] SIMD + IVF + HNSW..."
./main_ivf_hnsw.exe 2>&1 | tee "../$RESULTS_DIR/01g_simd_ivf_hnsw.txt"

cd ..

# ==========================================
# Phase 2: SIMD + OpenMP
# ==========================================
echo ""
echo "=== Phase 2: SIMD + OpenMP ==="
cd 02_cpu_simd_omp

echo "[2a] SIMD Flat + OpenMP..."
./main_flat_omp.exe 2>&1 | tee "../$RESULTS_DIR/02a_simd_flat_omp.txt"

echo "[2b] PQ + SIMD + OpenMP..."
./main_pq_omp.exe 2>&1 | tee "../$RESULTS_DIR/02b_pq_omp.txt"

echo "[2c] IVF + SIMD + OpenMP..."
./main_ivf_omp.exe 2>&1 | tee "../$RESULTS_DIR/02c_ivf_omp.txt"

echo "[2d] IVF + PQ + SIMD + OpenMP..."
./main_ivf_pq_omp.exe 2>&1 | tee "../$RESULTS_DIR/02d_ivf_pq_omp.txt"

cd ..

# ==========================================
# Phase 3: GPU CUDA
# ==========================================
echo ""
echo "=== Phase 3: GPU CUDA ==="
cd 04_gpu_cuda

echo "[3a] CUDA Flat Scan..."
./main_flat_cuda.exe 2>&1 | tee "../$RESULTS_DIR/03a_cuda_flat.txt"

echo "[3b] IVF + CUDA..."
./main_ivf_cuda.exe 2>&1 | tee "../$RESULTS_DIR/03b_ivf_cuda.txt"

echo "[3c] IVF + PQ + CUDA..."
./main_ivf_pq_cuda.exe 2>&1 | tee "../$RESULTS_DIR/03c_ivf_pq_cuda.txt"

cd ..

echo ""
echo "============================================"
echo "All benchmarks complete!"
echo "Results saved to $RESULTS_DIR/"
echo "============================================"
