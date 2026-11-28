"""Execute Stage 9: Generate Final_Report.pdf."""

from src.report_generator import build_final_report


def main() -> None:
    out = build_final_report()
    print(f"Generated {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
