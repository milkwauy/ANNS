@echo off
REM ============================================
REM Build Script for All ANNS Algorithms
REM ============================================

echo ==========================================
echo Building 01_cpu_simd (Pure SIMD)
echo ==========================================
cd /d "%~dp001_cpu_simd"
g++ -std=c++17 -O3 -mavx2 -o main_flat_simd.exe main_flat_simd.cc
g++ -std=c++17 -O3 -mavx2 -o main_sq.exe main_sq.cc
g++ -std=c++17 -O3 -mavx2 -o main_pq.exe main_pq.cc
g++ -std=c++17 -O3 -mavx2 -o main_ivf.exe main_ivf.cc
g++ -std=c++17 -O3 -mavx2 -o main_ivf_pq.exe main_ivf_pq.cc
g++ -std=c++17 -O3 -mavx2 -o main_hnsw.exe main_hnsw.cc
g++ -std=c++17 -O3 -mavx2 -o main_ivf_hnsw.exe main_ivf_hnsw.cc
echo CPU SIMD done.

echo ==========================================
echo Building 02_cpu_simd_omp (SIMD + OpenMP)
echo ==========================================
cd /d "%~dp002_cpu_simd_omp"
g++ -std=c++17 -O3 -mavx2 -fopenmp -o main_flat_omp.exe main_flat_omp.cc
g++ -std=c++17 -O3 -mavx2 -fopenmp -o main_pq_omp.exe main_pq_omp.cc
g++ -std=c++17 -O3 -mavx2 -fopenmp -o main_ivf_omp.exe main_ivf_omp.cc
g++ -std=c++17 -O3 -mavx2 -fopenmp -o main_ivf_pq_omp.exe main_ivf_pq_omp.cc
echo CPU SIMD+OMP done.

echo ==========================================
echo Building 04_gpu_cuda (GPU CUDA)
echo ==========================================
cd /d "%~dp004_gpu_cuda"
nvcc -O3 -o main_flat_cuda.exe main_flat_cuda.cu
nvcc -O3 -o main_ivf_cuda.exe main_ivf_cuda.cu
nvcc -O3 -o main_ivf_pq_cuda.exe main_ivf_pq_cuda.cu
echo GPU CUDA done.

echo ==========================================
echo All builds complete!
echo ==========================================
pause
