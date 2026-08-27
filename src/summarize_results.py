import csv


RESULTS_PATH = "results/benchmark_results.csv"


def load_results():
    results = []

    with open(
        RESULTS_PATH,
        "r",
        encoding="utf-8",
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            row["io_binding"] = row["io_binding"] == "True"

            numeric_fields = [
                "mean_ms",
                "p50_ms",
                "p95_ms",
                "p99_ms",
                "std_ms",
                "best_run_ms",
                "worst_run_ms",
                "run_std_ms",
                "fps",
            ]

            for field in numeric_fields:
                row[field] = float(row[field])

            results.append(row)

    return results


def find_result(
    results,
    backend,
    precision,
    io_binding,
):
    for result in results:
        if (
            result["backend"] == backend
            and result["precision"] == precision
            and result["io_binding"] == io_binding
        ):
            return result

    return None


def latency_reduction(baseline_ms, optimized_ms):
    return (
        (baseline_ms - optimized_ms)
        / baseline_ms
        * 100
    )


def throughput_speedup(baseline_fps, optimized_fps):
    return optimized_fps / baseline_fps


def main():
    results = load_results()

    pytorch_fp32 = find_result(
        results,
        backend="pytorch",
        precision="fp32",
        io_binding=False,
    )

    pytorch_fp16 = find_result(
        results,
        backend="pytorch",
        precision="fp16",
        io_binding=False,
    )

    onnx_fp32 = find_result(
        results,
        backend="onnxruntime",
        precision="fp32",
        io_binding=False,
    )

    onnx_iobinding = find_result(
        results,
        backend="onnxruntime",
        precision="fp32",
        io_binding=True,
    )

    print("\n========== BENCHMARK SUMMARY ==========\n")

    print(
        f"{'Backend':<25}"
        f"{'Precision':<12}"
        f"{'Mean (ms)':<12}"
        f"{'P95 (ms)':<12}"
        f"{'FPS':<12}"
    )

    print("-" * 73)

    for result in results:
        backend_name = result["backend"]

        if result["io_binding"]:
            backend_name += " + IO Binding"

        print(
            f"{backend_name:<25}"
            f"{result['precision']:<12}"
            f"{result['mean_ms']:<12.3f}"
            f"{result['p95_ms']:<12.3f}"
            f"{result['fps']:<12.2f}"
        )

    print("\n========== COMPARISONS ==========\n")

    if pytorch_fp32 and pytorch_fp16:

        reduction = latency_reduction(
            pytorch_fp32["mean_ms"],
            pytorch_fp16["mean_ms"],
        )

        speedup = throughput_speedup(
            pytorch_fp32["fps"],
            pytorch_fp16["fps"],
        )

        print("PyTorch FP32 -> PyTorch FP16")
        print(
            f"Latency change : {reduction:.2f}%"
        )
        print(
            f"Throughput     : {speedup:.2f}x"
        )

        if reduction < 0:
            print(
                "Result         : FP16 is slower "
                "than FP32 on this hardware."
            )

        print()

    if pytorch_fp32 and onnx_fp32:

        reduction = latency_reduction(
            pytorch_fp32["mean_ms"],
            onnx_fp32["mean_ms"],
        )

        speedup = throughput_speedup(
            pytorch_fp32["fps"],
            onnx_fp32["fps"],
        )

        print("PyTorch FP32 -> ONNX Runtime FP32")
        print(
            f"Latency reduction: {reduction:.2f}%"
        )
        print(
            f"Throughput speedup: {speedup:.2f}x"
        )
        print()

    if onnx_fp32 and onnx_iobinding:

        reduction = latency_reduction(
            onnx_fp32["mean_ms"],
            onnx_iobinding["mean_ms"],
        )

        speedup = throughput_speedup(
            onnx_fp32["fps"],
            onnx_iobinding["fps"],
        )

        print(
            "ONNX Runtime FP32 -> "
            "ONNX Runtime FP32 + I/O Binding"
        )

        print(
            f"Latency reduction: {reduction:.2f}%"
        )

        print(
            f"Throughput speedup: {speedup:.2f}x"
        )

        print()

    if pytorch_fp32 and onnx_iobinding:

        reduction = latency_reduction(
            pytorch_fp32["mean_ms"],
            onnx_iobinding["mean_ms"],
        )

        speedup = throughput_speedup(
            pytorch_fp32["fps"],
            onnx_iobinding["fps"],
        )

        print(
            "PyTorch FP32 -> "
            "ONNX Runtime FP32 + I/O Binding"
        )

        print(
            f"Latency reduction: {reduction:.2f}%"
        )

        print(
            f"Throughput speedup: {speedup:.2f}x"
        )


if __name__ == "__main__":
    main()