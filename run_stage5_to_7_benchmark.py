"""Execute Stages 5-7: Baseline, hyperparameter tuning, and model benchmarking."""

from src.models import run_benchmark_suite


def main() -> None:
    df = run_benchmark_suite()
    cols = ["model", "accuracy", "macro_f1", "weighted_f1", "roc_auc_ovr_macro", "train_time_sec", "inference_time_sec"]
    print("\n=== BENCHMARK RESULTS SUMMARY ===")
    print(df[cols].to_string(index=False))


if __name__ == "__main__":
    main()
