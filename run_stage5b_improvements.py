"""Run Stage 5b: Three ML Improvements — Cleanlab, Optuna, Stacking."""

from src.improvements import run_improvements


def main() -> None:
    print("=" * 70)
    print("STAGE 5b: ML IMPROVEMENTS (Cleanlab + Optuna + Stacking)")
    print("=" * 70)

    summary = run_improvements(n_optuna_trials=20)

    print("\n=== STAGE 5b COMPLETE ===")
    print("Cleanlab summary:", summary.get("cleanlab", {}))
    print(f"Optuna XGBoost best Val MF1 : {summary['optuna']['xgboost']['best_val_macro_f1']:.4f}")
    print(f"Optuna LightGBM best Val MF1: {summary['optuna']['lightgbm']['best_val_macro_f1']:.4f}")
    print(f"Stacking Val  MF1: {summary['stacking']['val_macro_f1']:.4f}")
    print(f"Stacking Test MF1: {summary['stacking']['test_macro_f1']:.4f}")
    print("\nResults saved to: results/improvements/")


if __name__ == "__main__":
    main()
