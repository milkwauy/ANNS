# ANNS 算法多架构综合分析与对比

近似最近邻搜索（ANNS）算法在 CPU SIMD / OpenMP / MPI / GPU CUDA / CAGRA 架构下的系统性能分析。

## 项目结构

```
├── 01_cpu_simd/         # 7种纯SIMD算法 (Flat/SQ/PQ/IVF/IVF+PQ/HNSW/IVF+HNSW)
├── 02_cpu_simd_omp/     # 4种SIMD+OpenMP算法
├── 03_cpu_simd_mpi/     # 2种SIMD+MPI算法
├── 04_gpu_cuda/         # 3种GPU CUDA算法 + PCIe优化
├── 06_gpu_cagra/        # CAGRA: NN_DESCENT图 + GPU Beam Search
├── 05_report/           # LaTeX报告 + VTune结果
├── anndata/             # 共享数据集 (需单独下载)
├── files/               # 生成的索引文件
└── hnswlib/             # HNSW图索引库
```

## 核心结果 (DEEP100K, k=10, RTX 4060)

| 算法 | Recall@10 | Latency | 加速比 |
|------|-----------|---------|--------|
| SIMD Flat | 0.99995 | 2,403us | 1× |
| SIMD+PQ | 0.9976 | 485us | 5.0× |
| SIMD+IVF | 0.9923 | 728us | 3.3× |
| SIMD+IVF+PQ | 0.9706 | 192us | 12.5× |
| **SIMD+HNSW** 🏆 | **0.9914** | **79us** | **30×** |
| CUDA Flat (pinned) | 0.99995 | 341us | 7.0× |
| IVF+CUDA | 0.9915 | 246us | 3.0× |
| CAGRA NN_DESCENT | 0.965 | 1,314us | 1.8× |

## 编译

### CPU (MinGW-W64)
```bash
cd 01_cpu_simd
g++ -std=c++17 -O3 -mavx2 -o main_xxx.exe main_xxx.cc
```

### GPU (NVCC + MSVC)
```bash
cd 04_gpu_cuda
nvcc -O3 -o main_xxx.exe main_xxx.cu
```

### LaTeX 报告
```bash
cd 05_report
xelatex final_report.tex && xelatex final_report.tex
```

## 数据集

DEEP100K 数据集需放入 `anndata/` 目录：
- `DEEP100K.base.100k.fbin` (37MB)
- `DEEP100K.query.fbin` (3.7MB)
- `DEEP100K.gt.query.100k.top100.bin` (7.7MB)

## 硬件

- CPU: Intel Core i7-13700K (Raptor Lake), 16C/24T
- GPU: NVIDIA GeForce RTX 4060 Laptop, 8GB GDDR6, CUDA 12.6
- RAM: 32GB DDR5-5600
- OS: Windows 11 Pro
