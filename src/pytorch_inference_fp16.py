import time

import numpy as np
import torch
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

from utils import save_benchmark_result


WARMUP_ITERATIONS = 100
BENCHMARK_ITERATIONS = 1000
RUNS = 5


def main():
    print("PyTorch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    weights = MobileNet_V3_Small_Weights.DEFAULT

    model = mobilenet_v3_small(weights=weights)
    model.eval()
    model.to(device)
    model.half()

    x = torch.randn(
        1,
        3,
        224,
        224,
        device=device,
        dtype=torch.float16,
    )

    print("Input shape:", x.shape)

    # -------------------------
    # Warm-up
    # -------------------------

    print(
        f"\nRunning {WARMUP_ITERATIONS} warm-up iterations..."
    )

    with torch.inference_mode():
        for _ in range(WARMUP_ITERATIONS):
            _ = model(x)

    torch.cuda.synchronize()

    # -------------------------
    # Multiple benchmark runs
    # -------------------------

    all_latencies = []
    run_means = []

    with torch.inference_mode():

        for run in range(RUNS):

            print(
                f"\nRun {run + 1}/{RUNS} "
                f"({BENCHMARK_ITERATIONS} iterations)"
            )

            latencies_ms = []

            for _ in range(BENCHMARK_ITERATIONS):

                torch.cuda.synchronize()

                start = time.perf_counter()

                _ = model(x)

                torch.cuda.synchronize()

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

    print("\n----- PyTorch FP16 Benchmark -----")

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
     backend="pytorch",
     precision="fp16",
     io_binding=False,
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