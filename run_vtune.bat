@echo off
REM ============================================
REM VTune Profiling Scripts for ANNS Algorithms
REM Requires: Intel VTune Profiler 2026.2+
REM Run from ann_final directory
REM ============================================

set VTUNE="C:\Program Files (x86)\Intel\oneAPI\vtune\latest\bin64\vtune.exe"
set RESULTS_DIR=05_report\vtune_results

if not exist "%RESULTS_DIR%" mkdir "%RESULTS_DIR%"

echo ============================================
echo VTune Profiling - Online Query Phase
echo ============================================

REM === CPU Pure SIMD ===
echo.
echo [1a] SIMD Flat Scan - Hotspots Analysis...
cd 01_cpu_simd
%VTUNE% -collect hotspots -knob sampling-mode=hw -knob enable-stack-collection=true -result-dir ..\%RESULTS_DIR%\vtune_simd_flat -- .\main_flat_simd.exe
cd ..

echo.
echo [1d] SIMD + IVF - Hotspots Analysis...
cd 01_cpu_simd
%VTUNE% -collect hotspots -knob sampling-mode=hw -result-dir ..\%RESULTS_DIR%\vtune_simd_ivf -- .\main_ivf.exe
cd ..

echo.
echo [1f] SIMD + HNSW - Hotspots Analysis...
cd 01_cpu_simd
%VTUNE% -collect hotspots -knob sampling-mode=hw -result-dir ..\%RESULTS_DIR%\vtune_simd_hnsw -- .\main_hnsw.exe
cd ..

echo.
echo [1g] SIMD + IVF + HNSW - Hotspots Analysis...
cd 01_cpu_simd
%VTUNE% -collect hotspots -knob sampling-mode=hw -result-dir ..\%RESULTS_DIR%\vtune_simd_ivf_hnsw -- .\main_ivf_hnsw.exe
cd ..

REM === SIMD + OpenMP ===
echo.
echo [2d] IVF+PQ+SIMD+OpenMP - Hotspots + Threading...
cd 02_cpu_simd_omp
%VTUNE% -collect threading -result-dir ..\%RESULTS_DIR%\vtune_ivf_pq_omp -- .\main_ivf_pq_omp.exe
cd ..

echo.
echo ============================================
echo VTune Profiling Complete!
echo Results saved to %RESULTS_DIR%
echo ============================================
echo.
echo Generate reports with:
echo   vtune -report hotspots -result-dir 05_report\vtune_results\vtune_simd_flat
echo   vtune -report threading -result-dir 05_report\vtune_results\vtune_ivf_pq_omp
echo.

pause
