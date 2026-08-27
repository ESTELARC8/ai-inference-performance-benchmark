import csv


results = [
    {
        "backend": "pytorch",
        "precision": "fp32",
        "io_binding": False,
        "mean_ms": 8.394,
        "p50_ms": 7.528,
        "p95_ms": 12.820,
        "p99_ms": 16.250,
        "std_ms": 2.131,
        "fps": 119.13,
    },
    {
        "backend": "pytorch",
        "precision": "fp16",
        "io_binding": False,
        "mean_ms": 8.243,
        "p50_ms": 7.823,
        "p95_ms": 10.513,
        "p99_ms": 13.347,
        "std_ms": 1.148,
        "fps": 121.31,
    },
    {
        "backend": "onnxruntime",
        "precision": "fp32",
        "io_binding": False,
        "mean_ms": 3.591,
        "p50_ms": 3.252,
        "p95_ms": 5.270,
        "p99_ms": 8.788,
        "std_ms": 0.970,
        "fps": 278.49,
    },
    {
        "backend": "onnxruntime",
        "precision": "fp32",
        "io_binding": True,
        "mean_ms": 3.218,
        "p50_ms": 2.832,
        "p95_ms": 5.145,
        "p99_ms": 7.421,
        "std_ms": 0.978,
        "fps": 310.76,
    },
]


def main():
    output_path = "results/benchmark_results.csv"

    fieldnames = results[0].keys()

    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)

        writer.writeheader()
        writer.writerows(results)

    print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()