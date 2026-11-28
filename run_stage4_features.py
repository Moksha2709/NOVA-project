"""Execute Stage 4: Fit-on-train packaging feature engineering."""

from src.feature_engineering import build_benchmark_features


def main() -> None:
    info = build_benchmark_features()
    print("=== STAGE 4 FEATURE ENGINEERING SUMMARY ===")
    for k, v in info.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
