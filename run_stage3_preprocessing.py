"""Execute Stage 3: Data cleaning and leakage-safe stratified group splitting."""

from src.preprocessing import clean_and_split


def main() -> None:
    summary = clean_and_split()
    print("=== STAGE 3 PREPROCESSING SUMMARY ===")
    for k, v in summary.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
