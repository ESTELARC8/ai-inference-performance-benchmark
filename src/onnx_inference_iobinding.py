import time

import numpy as np
import onnxruntime as ort
import torch

from utils import save_benchmark_result


WARMUP_ITERATIONS = 100
BENCHMARK_ITERATIONS = 1000
RUNS = 5


def main():
    model_path = "models/onnx/mobilenet_v3_small.onnx"

    ort.preload_dlls()

    session = ort.InferenceSession(
        model_path,
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    print("Active providers:")
    print(session.get_providers())

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    print("\nInput name:", input_name)
    print("Output name:", output_name)

    x = torch.randn(
        1,
        3,
        224,
        224,
        device="cuda",
        dtype=torch.float32,
    )

    print("Input shape:", tuple(x.shape))
    print("Input dtype:", x.dtype)
    print("Input device:", x.device)

    io_binding = session.io_binding()

    io_binding.bind_input(
        name=input_name,
        device_type="cuda",
        device_id=0,
        element_type=np.float32,
        shape=tuple(x.shape),
        buffer_ptr=x.data_ptr(),
    )

    io_binding.bind_output(
        name=output_name,
        device_type="cuda",
        device_id=0,
    )

    # -------------------------
    # Warm-up
    # -------------------------

    print(
        f"\nRunning {WARMUP_ITERATIONS} warm-up iterations..."
    )

    for _ in range(WARMUP_ITERATIONS):
        session.run_with_iobinding(io_binding)

    # -------------------------
    # Multiple benchmark runs
    # -------------------------

    all_latencies = []
    run_means = []

    for run in range(RUNS):

        print(
            f"\nRun {run + 1}/{RUNS} "
            f"({BENCHMARK_ITERATIONS} iterations)"
        )

        latencies_ms = []

        for _ in range(BENCHMARK_ITERATIONS):

            start = time.perf_counter()

            session.run_with_iobinding(io_binding)

            end = time.perf_counter()

            latency_ms = (end - start) * 1000

            latencies_ms.append(latency_ms)

        run_mean = np.mean(latencies_ms)

        run_means.append(run_mean)
        all_latencies.extend(latencies_ms)

        print(
            f"Run mean latency: {run_mean:.3f} ms"
        )

    # -------------------------
    # Global metrics
    # -------------------------

    mean_latency = np.mean(all_latencies)
    p50_latency = np.percentile(all_latencies, 50)
    p95_latency = np.percentile(all_latencies, 95)
    p99_latency = np.percentile(all_latencies, 99)
    std_latency = np.std(all_latencies)

    fps = 1000 / mean_latency

    best_run = np.min(run_means)
    worst_run = np.max(run_means)
    run_std = np.std(run_means)

    print("\n----- ONNX Runtime FP32 I/O Binding -----")

    print(f"Global mean   : {mean_latency:.3f} ms")
    print(f"P50 latency   : {p50_latency:.3f} ms")
    print(f"P95 latency   : {p95_latency:.3f} ms")
    print(f"P99 latency   : {p99_latency:.3f} ms")
    print(f"Global std    : {std_latency:.3f} ms")

    print(f"\nBest run      : {best_run:.3f} ms")
    print(f"Worst run     : {worst_run:.3f} ms")
    print(f"Run std       : {run_std:.3f} ms")

    print(f"\nThroughput    : {fps:.2f} FPS")

    save_benchmark_result(
     backend="onnxruntime",
     precision="fp32",
     io_binding=True,
     mean_ms=mean_latency,
     p50_ms=p50_latency,
     p95_ms=p95_latency,
     p99_ms=p99_latency,
     std_ms=std_latency,
     best_run_ms=best_run,
     worst_run_ms=worst_run,
     run_std_ms=run_std,
     fps=fps,
)


if __name__ == "__main__":
    main()