
"""
Experiment 7: Profiling and GPU Utilization
Analyzes PyTorch Chrome trace JSON files.
"""

import collections
import json
import sys

GAP_US = 50

COMPUTE_HINTS = (
    "gemm", "sgemm", "cutlass",
    "cublas", "conv", "wmma"
)


# Merge overlapping time intervals
def merge(intervals):
    intervals = sorted(intervals)
    result = []

    for start, end in intervals:
        if result and start <= result[-1][1]:
            result[-1][1] = max(result[-1][1], end)
        else:
            result.append([start, end])

    return result


# Calculate total interval duration
def total(intervals):
    return sum(end - start for start, end in intervals)


# Calculate overlap between copy and kernel intervals
def overlap(a, b):
    i = j = duration = 0

    while i < len(a) and j < len(b):

        start = max(a[i][0], b[j][0])
        end = min(a[i][1], b[j][1])

        if end > start:
            duration += end - start

        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1

    return duration


# Classify kernels using profiler names
def label(name):
    name = name.lower()

    if any(hint in name for hint in COMPUTE_HINTS):
        return "compute-bound"

    return "memory-bound"


# Analyze one trace file
def analyze(path):

    with open(path, encoding="utf-8") as file:
        data = json.load(file)

    events = (
        data["traceEvents"]
        if isinstance(data, dict)
        else data
    )

    kernels = []
    copies = []

    kernel_names = collections.defaultdict(
        lambda: [0, 0.0]
    )

    copy_names = collections.defaultdict(
        lambda: [0, 0.0]
    )

    for event in events:

        if event.get("ph") != "X":
            continue

        category = event.get("cat", "")
        start = event["ts"]
        duration = event.get("dur", 0)
        name = event.get("name", "Unknown")

        if category == "kernel":

            kernels.append([start, start + duration])

            kernel_names[name[:60]][0] += 1
            kernel_names[name[:60]][1] += duration

        elif category in ("gpu_memcpy", "gpu_memset"):

            copies.append([start, start + duration])

            copy_names[name[:60]][0] += 1
            copy_names[name[:60]][1] += duration

    if not kernels:
        print(f"{path}: No GPU kernels found in trace")
        return None

    kernels = merge(kernels)
    copies = merge(copies)

    start_time = min(
        kernels[0][0],
        copies[0][0] if copies else kernels[0][0]
    )

    end_time = max(
        kernels[-1][1],
        copies[-1][1] if copies else kernels[-1][1]
    )

    window = end_time - start_time
    busy = total(kernels)
    copy_busy = total(copies)

    gaps = [
        kernels[i + 1][0] - kernels[i][1]
        for i in range(len(kernels) - 1)
    ]

    large_gaps = [
        gap for gap in gaps if gap > GAP_US
    ]

    print("=" * 65)
    print(path)
    print("=" * 65)

    print(f"Profiled window            : {window / 1000:.2f} ms")
    print(f"Kernel busy time           : {busy / 1000:.2f} ms")
    print(f"GPU utilization            : {100 * busy / window:.1f} %")
    print(f"Copy busy time             : {copy_busy / 1000:.2f} ms")
    print(
        f"Copy overlapped with kernel: "
        f"{overlap(kernels, copies) / 1000:.2f} ms"
    )

    print(
        f"Idle gaps > {GAP_US} us        : "
        f"{len(large_gaps)}"
        f" (total {sum(large_gaps) / 1000:.2f} ms)"
    )

    print("\nKERNELS")
    print(f"{'Calls':>6} {'Total ms':>10} {'Label':<14} Name")

    for name, (count, duration) in sorted(
        kernel_names.items(),
        key=lambda item: -item[1][1]
    ):

        print(
            f"{count:6d} "
            f"{duration / 1000:10.2f} "
            f"{label(name):<14} "
            f"{name}"
        )

    print("\nMEMORY COPIES")
    print(f"{'Calls':>6} {'Total ms':>10} Name")

    for name, (count, duration) in sorted(
        copy_names.items(),
        key=lambda item: -item[1][1]
    ):

        print(
            f"{count:6d} "
            f"{duration / 1000:10.2f} "
            f"{name}"
        )

    print()

    return window, busy, copy_busy, overlap(kernels, copies), len(large_gaps)


# Main function
def main():

    if len(sys.argv) < 2:
        raise SystemExit(
            "Usage: python analyze_trace.py trace_*.json"
        )

    results = []

    for path in sys.argv[1:]:

        result = analyze(path)

        if result:
            results.append((path, result))

    if len(results) > 1:

        print("SUMMARY")

        print(
            f"{'File':<24}"
            f"{'Window ms':>12}"
            f"{'Util %':>10}"
            f"{'Overlap ms':>13}"
            f"{'Gaps':>8}"
        )

        for path, (window, busy, _, ov, gaps) in results:

            print(
                f"{path:<24}"
                f"{window / 1000:12.1f}"
                f"{100 * busy / window:10.1f}"
                f"{ov / 1000:13.1f}"
                f"{gaps:8d}"
            )


if __name__ == "__main__":
    main()
