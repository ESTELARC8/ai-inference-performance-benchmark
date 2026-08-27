import csv
import os


RESULTS_PATH = "results/benchmark_results.csv"


def save_benchmark_result(
    backend,
    precision,
    io_binding,
    mean_ms,
    p50_ms,
    p95_ms,
    p99_ms,
    std_ms,
    best_run_ms,
    worst_run_ms,
    run_std_ms,
    fps,
):
    fieldnames = [
        "backend",
        "precision",
        "io_binding",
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

    row = {
        "backend": backend,
        "precision": precision,
        "io_binding": io_binding,
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(p50_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "p99_ms": round(p99_ms, 3),
        "std_ms": round(std_ms, 3),
        "best_run_ms": round(best_run_ms, 3),
        "worst_run_ms": round(worst_run_ms, 3),
        "run_std_ms": round(run_std_ms, 3),
        "fps": round(fps, 2),
    }

    file_exists = (
        os.path.exists(RESULTS_PATH)
        and os.path.getsize(RESULTS_PATH) > 0
    )

    with open(
        RESULTS_PATH,
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)

    print(f"\nResult saved to: {RESULTS_PATH}")