# Experiment 7: Profiling and GPU Utilization

> **In Plain English:** Imagine a chef who stops cooking every time they walk to the fridge to grab the next ingredient, and only grabs the next ingredient after finishing the dish. Half the time, the stove sits completely empty!
> This project measures how much time an expensive graphics card (GPU) wastes **waiting for data** instead of doing math, and then fixes it by loading the next batch of data *at the exact same time* the GPU is computing the current one—cutting total runtime in half (**3.877 s → 1.865 s**, **2.08x faster**) and raising GPU utilization from **47.2%** to **94.3%**.

---

## Objectives

### For Non-Technical Readers
- **Find wasted GPU time:** Discover why a fast GPU still spends more than half its time idle when data arrives one piece at a time.
- **Stop waiting, start overlapping:** Keep the GPU continuously busy by loading the *next* batch of data while the *current* batch is being processed (like prepping the next dish while the current one cooks).
- **Identify what limits speed:** Tell apart tasks that are slow because the GPU is doing heavy math (*compute-bound*) versus tasks that are slow just moving numbers around in memory (*memory-bound*).
- **Prove it is faster *and* still accurate:** Confirm the optimized version runs twice as fast while producing the exact same numerical result (`Checksum: 4.198830e+09`).

### Technical Learning Outcomes
1. Capture a timeline of a GPU program (`torch.profiler` / Perfetto) and identify idle GPU gaps and host-to-device data transfers.
2. Classify each GPU kernel as **compute-bound** or **memory-bound** using arithmetic intensity vs. the GPU's ridge point.
3. Apply **pinned host memory**, **two CUDA streams**, and **double buffering** to overlap data transfers with computation.
4. Quantify the improvement using GPU utilization (`nvidia-smi` and trace busy/span %) and total execution time.

---

## Hardware & Environment

- **GPU:** NVIDIA GeForce RTX 5060 Ti (16 GB, ~23.7 TFLOP/s FP32, 448 GB/s memory bandwidth, ridge point ≈ 52.9 FLOP/byte)
- **Driver / CUDA UMD:** NVIDIA-SMI 621.40 / CUDA 13.5
- **Python / PyTorch:** Python 3.11.9 / PyTorch 2.15.0+cu134

## Repository Contents

- `gpu_workload.py` — Runs the GPU test in two modes: `baseline` (slow, one-step-at-a-time) and `optimized` (fast, overlapping data transfer and compute), and saves timeline trace files.
- `analyze_trace.py` — Reads the timeline files (`trace_*.json`) and prints a plain summary of GPU busy percentage, idle gaps, and kernel types.
- `trace_baseline.json`, `trace_optimized.json` — Recorded timeline files (10 profiled batches each).
- `smi_baseline.csv`, `smi_optimized.csv` — `nvidia-smi` utilization and memory logs sampled every 100 ms.
- `screenshots/` — Terminal outputs, Perfetto timeline captures, and comparison charts.

---

## How to Run (Step-by-Step)

### 1. Prerequisites
You need a computer with an **NVIDIA GPU**, **Python 3.9+**, and **PyTorch with CUDA** installed. Close heavy GPU apps (games, video players, other ML notebooks) so measurements stay clean.

Check that Python, your NVIDIA driver, and PyTorch GPU support are working:
```bash
nvidia-smi
python --version
python -c "import torch; print('CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0))"
```
*(If `CUDA` prints `False`, install PyTorch with CUDA support from [pytorch.org](https://pytorch.org/get-started/locally/), e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu121`.)*

### 2. Get the Code
```bash
git clone https://github.com/ADITYAGAVIMATH/Understanding-PGC-E7-GPU-Profiling-Utilization.git
cd PGC-E8-Profiling-And-GPU-Utilization
```

### 3. Run the "Before" (Baseline) Test
This runs the unoptimized version (normal CPU memory + waiting for each step to finish before starting the next) and saves `trace_baseline.json`:
```bash
python gpu_workload.py --mode baseline --profile
```
*(Optional — to record live GPU % in the background while running, open a second terminal first and run `nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_baseline.csv`, then press `Ctrl+C` once the script finishes.)*

### 4. Run the "After" (Optimized) Test
This runs the improved version (pinned memory + two CUDA streams + double buffering) and saves `trace_optimized.json`. Check that the printed **Checksum** matches the baseline run:
```bash
python gpu_workload.py --mode optimized --profile
```
*(Optional live GPU % logging in a second terminal: `nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv -lms 100 > smi_optimized.csv`, stop with `Ctrl+C` when done. Tip: add `--batches 400` if your GPU finishes too fast for `nvidia-smi` to catch enough samples.)*

### 5. Compare the Results Automatically
Run the analyzer on both saved trace files to see the utilization jump, idle-gap reduction, and overlap time:
```bash
python analyze_trace.py trace_baseline.json trace_optimized.json
```

### 6. View the Visual Timeline (No Coding Needed)
1. Open **[ui.perfetto.dev](https://ui.perfetto.dev)** in your browser.
2. Click **Open trace file** and load `trace_baseline.json` (zoom into ~3 batches to see the empty idle gaps between copies and compute).
3. Repeat with `trace_optimized.json` to see data copies (`Memcpy`) running side-by-side with GPU math (`kernel`).

---

## Results Summary

### Table 1: GPU Utilization & Run Time (200 batches, ~67 MB/batch)

| Metric | Baseline | Optimized | Change / Speedup |
| :--- | :--- | :--- | :--- |
| **GPU model** | NVIDIA GeForce RTX 5060 Ti | NVIDIA GeForce RTX 5060 Ti | — |
| **Total time (200 batches)** | `3.877 s` | `1.865 s` | **`2.08x` faster** (`-2.012 s`) |
| **Time per batch** | `19.39 ms` | `9.32 ms` | `-10.07 ms` |
| **Throughput** | `51.6 batches/s` | `107.2 batches/s` | `+107.8%` |
| **GPU-Util, `nvidia-smi` avg (active burst)** | `76.1 %` (73–79%) | `100.0 %` (100%) | `+23.9 points` |
| **Kernel busy / window (10 profiled batches)** | `47.2 %` (`97.37 / 206.41 ms`) | `94.3 %` (`98.17 / 104.09 ms`) | `+47.1 points` |
| **Idle gaps > 50 us** | `10` (`97.15 ms`) | `0` (`0.00 ms`) | Removed |
| **Copy overlapped with kernels** | `0.00 ms` | `45.48 ms` | Overlap achieved |
| **Host-to-device copy (10 batches)** | Pageable (`104.10 ms`) | Pinned (`51.07 ms`) | `2.04x` faster copy |
| **Checksum** | `4.198830e+09` | `4.198830e+09` | Identical |

*(Note: `exp7_execution_time_comparison.png` plots an earlier `3.863 s` baseline timing run vs `1.865 s` optimized.)*

### Table 2: Kernel Classification (Baseline, 10 Profiled Batches)

- **RTX 5060 Ti Ridge Point:** $23{,}700\text{ GFLOP/s} \div 448\text{ GB/s} \approx 52.9\text{ FLOP/byte}$

| Kernel (profiler) | Calls | Total ms (Baseline) | Total ms (Optimized) | AI (FLOP/byte) | Label |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `cutlass_80_simt_sgemm_128x128` (GEMM) | 30 | 60.23 | 64.28 | ~249 | **Compute-bound** |
| `vectorized_elementwise` (`add_`) | 30 | 12.57 | 11.06 | 0.125 | **Memory-bound** |
| `vectorized_elementwise` (`mul_`) | 30 | 11.55 | 10.67 | 0.125 | **Memory-bound** |
| `vectorized_elementwise` (`relu`) | 30 | 11.24 | 10.77 | 0.125 | **Memory-bound** |
| `reduce_kernel` (`sum`) | 10 | 1.79 | 1.39 | 0.25 | **Memory-bound** |
| **Total Kernel Time** | **130** | **97.37** | **98.17** | — | — |

### Bottlenecks Found & Fixes Applied

| # | Bottleneck Found (Evidence) | Fix Applied | Result |
| :---: | :--- | :--- | :--- |
| 1 | **Pageable host memory:** `Memcpy HtoD (Pageable -> Device)` took `104.10 ms` across 10 batches via a hidden staging buffer. | Allocate input/output host buffers with `.pin_memory()`. | H2D copy time cut from `104.10 ms` to `51.07 ms` (~2x faster). |
| 2 | **Serial copy and compute:** 10 idle GPU gaps totaling `97.15 ms`; utilization `47.2%`. | Two CUDA streams (`copy_s`, `comp_s`) + double buffering (`buffers[2]`) to prefetch batch `i+1` while computing batch `i`. | Utilization rose from `47.2%` to `94.3%`; idle gaps dropped to `0`; `45.48 ms` overlap achieved. |
| 3 | **Blocking `.cpu()` every batch:** Host stalls waiting for each batch before issuing the next copy. | Non-blocking D2H into pinned `out_host` with a single `torch.cuda.synchronize()` at the end. | Copy/compute pipeline stays full. |
| 4 | **Three separate element-wise kernels:** `relu`, `mul_`, and `add_` each re-read/write the 67 MB tensor (`35.36 ms` total in baseline). | Not fixed in this lab (future work: kernel fusion / `torch.compile`). | Noted for discussion. |

---

## Step 4 & Viva Reference

### Step 4 Code Questions
- **Pinned memory allocation:** `make_host_batches()` (`batch.pin_memory()` when `pinned=True`) and `out_host = torch.empty(nbatches, rows).pin_memory()` in `run_optimized()`.
- **Stream assignment:** `copy_s` executes async H2D copies (`buffers[k].copy_(..., non_blocking=True)`); `comp_s` executes `compute(...)` and async D2H (`out_host[i].copy_(..., non_blocking=True)`).
- **Removing `freed[k]` and `copied[k]`:** Causes data races across streams—`comp_s` could read `buffers[k]` before `copy_s` finishes filling it, or `copy_s` could overwrite `buffers[k]` while `comp_s` is still computing on it.

### Viva Questions
1. **GPU utilization & why `nvidia-smi` can show 100% when not fully efficient:** GPU utilization is the fraction of time the GPU is actively executing kernels rather than sitting idle. `nvidia-smi` polls at coarse intervals (~100 ms–1 s) and reports 100% if *any* work ran during that window (as seen in our optimized run: `100.0%` in `nvidia-smi` vs `94.3%` in the microsecond trace), and it also does not reflect SM occupancy or memory stalls.
2. **Why pinned memory is faster than pageable memory:** Pageable memory can be swapped/moved by the OS, so the CUDA driver must first copy it into a hidden pinned staging buffer on the CPU before DMAing it to the GPU. Pinned (page-locked) memory stays fixed in physical RAM so the GPU DMA engine reads it directly and supports `non_blocking=True` async transfers.
3. **Why overlapping copy and compute needs two streams and two device buffers:** Operations within a single CUDA stream execute strictly sequentially, so independent `copy_s` and `comp_s` streams are required for hardware concurrency between the copy engine and SMs. Two device buffers (double buffering) are needed so `copy_s` can prefetch batch `i+1` into `buffers[(i+1)%2]` without overwriting `buffers[i%2]` while `comp_s` is still computing on batch `i`.
4. **Arithmetic intensity, ridge point, and small GEMMs:** Arithmetic intensity ($\text{AI}$) is FLOPs performed per byte moved from/to GPU memory. The ridge point is $\text{Peak FLOP/s} \div \text{Peak Memory Bandwidth}$ (~`52.9 FLOP/byte` on the RTX 5060 Ti). Kernels above the ridge point are compute-bound; those below are memory-bound. A GEMM is **not** always compute-bound—for tiny matrices (e.g., small $M, N, K$ or skinny shapes), data reuse drops and $\text{AI}$ falls below the ridge point, making it memory-bound or launch-overhead-bound.
5. **Two reasons speedup is below the theoretical limit:** (a) Initial H2D fill for batch `0` and final D2H drain cannot be hidden behind compute; (b) Host launch/event synchronization overhead, PCIe/WDDM scheduling contention, and the 3 unfused memory-bound elementwise kernels limit overlap efficiency.
6. **Why the checksums must match:** Optimization must preserve numerical correctness—if asynchronous streams or missing event synchronization introduced a data race, `run_optimized()` would read stale or partially overwritten buffers and produce a corrupted checksum.

---

## Pending Work
- Replace `screenshots/baseline_timeline.png` and `screenshots/optimized_timeline.png` with zoomed-in (~3 batches) Perfetto screenshots that explicitly annotate the idle gaps (Before) and copy/kernel overlap (After).
