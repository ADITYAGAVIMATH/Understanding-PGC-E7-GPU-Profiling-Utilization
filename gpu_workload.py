
"""
Experiment 7: Profiling and GPU Utilization

Baseline:
- Pageable host memory
- One default CUDA stream
- Blocking data transfers

Optimized:
- Pinned host memory
- Two CUDA streams
- Double buffering
- Overlapping data transfer and computation
"""

import argparse
import math
import time
import torch


# ---------------------------------------------------------
# 1. Create GPU weights
# ---------------------------------------------------------

def make_weights(n):
    generator = torch.Generator().manual_seed(1)
    return (
        torch.randn(n, n, generator=generator) / math.sqrt(n)
    ).cuda()


# ---------------------------------------------------------
# 2. Create batches in host memory
# ---------------------------------------------------------

def make_host_batches(rows, cols, pinned, unique=4):
    generator = torch.Generator().manual_seed(0)
    batches = []

    for _ in range(unique):
        batch = torch.randn(rows, cols, generator=generator)

        if pinned:
            batch = batch.pin_memory()

        batches.append(batch)

    return batches


# ---------------------------------------------------------
# 3. GPU computation
# ---------------------------------------------------------

def compute(x, w, reps):
    y = x

    for _ in range(reps):
        y = y @ w
        y = torch.relu(y)
        y = y.mul_(0.5).add_(1.0)

    return y.sum(dim=1)


# ---------------------------------------------------------
# 4. BASELINE execution
# ---------------------------------------------------------

def run_baseline(host, w, reps, nbatches):
    results = []

    for i in range(nbatches):
        # Blocking host-to-device transfer
        x = host[i % len(host)].cuda()

        # Perform GPU computation
        result = compute(x, w, reps)

        # Blocking device-to-host transfer
        results.append(result.cpu())

    torch.cuda.synchronize()

    return torch.stack(results)


# ---------------------------------------------------------
# 5. OPTIMIZED execution
# ---------------------------------------------------------

def run_optimized(host, w, reps, nbatches):

    rows, cols = host[0].shape

    # Create two CUDA streams
    copy_s = torch.cuda.Stream()
    comp_s = torch.cuda.Stream()

    # Allocate two GPU buffers (double buffering)
    buffers = [
        torch.empty(rows, cols, device="cuda")
        for _ in range(2)
    ]

    # Events for buffer synchronization
    copied = [torch.cuda.Event() for _ in range(2)]
    freed = [torch.cuda.Event() for _ in range(2)]

    # Pinned output memory
    out_host = torch.empty(nbatches, rows).pin_memory()

    torch.cuda.synchronize()

    for event in freed:
        event.record(comp_s)

    def issue_copy(i):
        k = i % 2

        # Wait until the buffer is free
        copy_s.wait_event(freed[k])

        with torch.cuda.stream(copy_s):
            buffers[k].copy_(
                host[i % len(host)],
                non_blocking=True
            )

            copied[k].record(copy_s)

    # Start first transfer
    issue_copy(0)

    for i in range(nbatches):
        k = i % 2

        # Prefetch the next batch
        if i + 1 < nbatches:
            issue_copy(i + 1)

        # Wait until current batch is copied
        comp_s.wait_event(copied[k])

        with torch.cuda.stream(comp_s):

            # Perform GPU computation
            result = compute(buffers[k], w, reps)

            # Mark buffer as free after computation
            freed[k].record(comp_s)

            # Asynchronous device-to-host transfer
            out_host[i].copy_(result, non_blocking=True)

    torch.cuda.synchronize()

    return out_host


# ---------------------------------------------------------
# 6. Main program
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["baseline", "optimized"],
        required=True
    )

    parser.add_argument("--batches", type=int, default=200)
    parser.add_argument("--rows", type=int, default=16384)
    parser.add_argument("--cols", type=int, default=1024)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-batches", type=int, default=10)

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not available.")

    pinned = args.mode == "optimized"

    function = run_optimized if pinned else run_baseline

    host = make_host_batches(
        args.rows, args.cols, pinned
    )

    weights = make_weights(args.cols)

    print("GPU       :", torch.cuda.get_device_name(0))
    print("Mode      :", args.mode)
    print(
        "Batch size:",
        f"{args.rows * args.cols * 4 / 1e6:.0f} MB"
    )

    # Warm-up
    function(host, weights, args.reps, 3)
    torch.cuda.synchronize()

    # Measure execution time
    start = time.perf_counter()

    results = function(
        host, weights, args.reps, args.batches
    )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    print("Batches    :", args.batches)
    print(f"Total time : {elapsed:.3f} s")
    print(f"Per batch  : {elapsed / args.batches * 1000:.2f} ms")
    print(f"Throughput : {args.batches / elapsed:.1f} batches/s")
    print(f"Checksum   : {results.double().sum().item():.6e}")

    # GPU profiling
    if args.profile:

        from torch.profiler import profile, ProfilerActivity

        with profile(
            activities=[
                ProfilerActivity.CPU,
                ProfilerActivity.CUDA
            ]
        ) as prof:

            function(
                host,
                weights,
                args.reps,
                args.profile_batches
            )

            torch.cuda.synchronize()

        filename = f"trace_{args.mode}.json"

        prof.export_chrome_trace(filename)

        print("\nTrace saved:", filename)

        for key in ("cuda_time_total", "device_time_total"):
            try:
                print(
                    prof.key_averages().table(
                        sort_by=key,
                        row_limit=10
                    )
                )
                break
            except Exception:
                continue


if __name__ == "__main__":
    main()
