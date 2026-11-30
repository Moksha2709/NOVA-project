"""
Build and EXECUTE the results-walkthrough notebooks in notebooks/.

The notebooks load the saved outputs of the pipeline scripts (they do not retrain - the full pipeline takes hours;
see README run order). Cells are executed here by a minimal in-process runner so the .ipynb files ship with real
outputs even without a Jupyter kernel installed; opening them in Jupyter and running all cells gives the same result.
"""
from __future__ import annotations

import ast
import base64
import contextlib
import io
import os
import traceback
from pathlib import Path

import nbformat as nbf
import pandas as pd

NB_DIR = Path("notebooks")

SETUP = """import json, os
from pathlib import Path
import pandas as pd
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 80)
ROOT = Path('..') if Path('../results').exists() else Path('.')
R, PD, PLOTS = ROOT / 'results', ROOT / 'data/processed', ROOT / 'results/plots'
def load(p): return json.loads(Path(p).read_text(encoding='utf-8'))"""

NOTEBOOKS: dict[str, list[tuple[str, str]]] = {
    "01_data_exploration.ipynb": [
        ("md", "# 1. Data and exploratory analysis\nOpen Food Facts `food.parquet` (Hugging Face `openfoodfacts/product-database`, "
               "downloaded 2026-11-28, ODbL). Produced by `run_stage1.py` and `run_stage2_eda.py`."),
        ("code", SETUP),
        ("code", "s1 = load(PD / 'stage1_summary.json')\n"
                 "print(f\"raw rows {s1['total_rows']:,} | columns {s1['num_columns']} | valid NOVA rows {s1['valid_nova_rows']:,} "
                 "({100*s1['valid_nova_rows']/s1['total_rows']:.1f}%)\")"),
        ("code", "eda = load(PD / 'eda_summary.json')\n"
                 "pd.DataFrame({'count': eda['nova_counts'], 'percent': eda['nova_pct']}).rename_axis('NOVA')"),
        ("md", "Missingness depends on the class: ingredient text is missing mostly for NOVA 1/2, never for NOVA 3/4 "
               "(OFF cannot assign 3/4 without ingredients)."),
        ("code", "pd.DataFrame(eda['missing_by_nova_pct']).T"),
        ("code", "pd.Series(eda['label_reliability_diagnostics'])"),
        ("code", "show(PLOTS / '01_nova_class_distribution.png')"),
        ("code", "show(PLOTS / '03_missing_by_nova.png')"),
        ("code", "show(PLOTS / '04_nutrition_by_nova.png')"),
        ("code", "show(PLOTS / '07_top_additives.png')"),
    ],
    "02_preprocessing.ipynb": [
        ("md", "# 2. Cleaning and the grouped train/validation/test split\nProduced by `run_stage3_preprocessing.py`."),
        ("code", SETUP),
        ("code", "s3 = load(PD / 'stage3_preprocessing_summary.json')\n"
                 "pd.Series({k: v for k, v in s3.items() if not isinstance(v, (dict, list))})"),
        ("md", "Leakage check: no shared groups or barcodes between the splits used for every reported number."),
        ("code", "cols = ['split_group_id', 'code']\n"
                 "tr = pd.read_parquet(PD / 'train_bench.parquet', columns=cols)\n"
                 "va = pd.read_parquet(PD / 'val_bench.parquet', columns=cols)\n"
                 "te = pd.read_parquet(PD / 'test_bench.parquet', columns=cols)\n"
                 "for a, b, n in [(tr, te, 'train-test'), (tr, va, 'train-val'), (va, te, 'val-test')]:\n"
                 "    print(n, 'shared groups:', len(set(a.split_group_id) & set(b.split_group_id)), '| shared barcodes:', len(set(a.code) & set(b.code)))"),
        ("code", "pd.read_csv(PD / 'grouping_strategy_comparison.csv')"),
    ],
    "03_feature_engineering.ipynb": [
        ("md", "# 3. Feature engineering\nFeature groups by information source (`run_stage4_features.py`, `src/hybrid_pipeline.py`)."),
        ("code", SETUP),
        ("code", "s4 = load(PD / 'stage4_feature_summary.json')\n"
                 "pd.DataFrame({m: v['group_counts'] for m, v in s4['modes'].items()}).fillna(0).astype(int)"),
        ("code", "prov = pd.read_csv(R / 'feature_provenance.csv')\nprov.head(15)"),
        ("md", "PCA on the 278 raw_text_packaging features (fitted on training rows): variance is spread thinly."),
        ("code", "pca = load(R / 'required_200k/tuning_details.json')['pca_analysis']\npd.Series(pca)"),
        ("code", "show(R / 'required_200k/plots/09_pca_explained_variance.png')"),
        ("md", "Hybrid configuration chosen on validation (text model, missing-value strategy, GBDT parameters):"),
        ("code", "load(R / 'v2_experiments/hyperparameters_bench.json')"),
    ],
    "04_model_benchmarking.ipynb": [
        ("md", "# 4. Model benchmarking\nEvery model is trained on the same 200,000 products and scored on the same 20,000-product test "
               "set. S1 = required benchmark, S3-S6 = hybrid models (S6 = final); R1/R2 = 70k scale reference. `selected_by_val` marks the "
               "validation-selected model per stage."),
        ("code", SETUP),
        ("code", "allr = pd.read_csv(R / 'ALL_MODELS_RESULTS.csv')\n"
                 "allr[['stage','model','val_macro_f1','macro_f1','accuracy','weighted_f1','roc_auc_ovr_macro','train_time_sec','inference_time_sec','selected_by_val']].round(4)"),
        ("md", "Per-class precision / recall / F1 / one-vs-rest ROC-AUC (required benchmark):"),
        ("code", "pc = [c for c in allr.columns if c.split('_nova_')[0] in ('precision','recall','f1','roc_auc') and '_nova_' in c]\n"
                 "allr[allr.stage.str.startswith('S1')][['model'] + pc].round(3)  # 200k required benchmark"),
        ("md", "Decision tree: depth and pruning sweeps (3-fold group CV macro F1)."),
        ("code", "dt = load(R / 'required_200k/tuning_details.json')['decision_tree']\n"
                 "print('best:', dt['best_params'])\npd.DataFrame(dt['depth_sweep'])"),
        ("code", "pd.DataFrame(dt['pruning_sweep'])"),
        ("code", "show(R / 'required_200k/plots/08_decision_tree_depth_pruning.png')"),
        ("code", "pd.DataFrame({k: v['best_params'] for k, v in load(R / 'required_200k/tuning_details.json').items() if isinstance(v, dict) and 'best_params' in v}).T"),
        ("md", "Is each improvement real? Paired group bootstrap (B=1000) on the test set:"),
        ("code", "pd.read_csv(R / 'final_bootstrap_ci.csv').round(4)"),
        ("code", "show(PLOTS / '22_stage_progression.png')"),
        ("code", "show(PLOTS / '23_all_confusion_matrices.png')"),
        ("code", "show(PLOTS / '24_final_confusion_matrix.png')"),
    ],
    "05_extra_analysis.ipynb": [
        ("md", "# 5. Extra analysis\nHow much of the label each information source recovers, why the model predicts what it does, "
               "where it fails, and how robust it is."),
        ("code", SETUP),
        ("code", "pd.read_csv(R / 'required_200k/ablation_results.csv')[['experiment','n_features','macro_f1','accuracy','nova4_precision','nova4_recall','nova4_f1']].round(4)"),
        ("code", "show(R / 'required_200k/plots/11_information_recovery_and_ablation.png')"),
        ("code", "show(R / 'required_200k/plots/15_nova4_recovery_by_modality.png')"),
        ("md", "SHAP of the final text-informed LightGBM (4,000 test products):"),
        ("code", "print(load(R / 'final_shap_summary.json'))\npd.read_csv(R / 'final_shap_importance.csv').head(20).round(3)"),
        ("code", "show(PLOTS / '25_final_shap_by_class.png')"),
        ("code", "show(PLOTS / '26_final_shap_beeswarm_nova4_nova3.png')"),
        ("code", "show(R / 'required_200k/plots/14_2d_class_separation_pca_tsne.png')"),
        ("md", "Robustness of the final models by language, country, ingredient presence and brand novelty:"),
        ("code", "pd.read_csv(R / 'final_robustness_subgroups.csv').round(4)"),
        ("md", "Stress test on the final model (through the app's input path):"),
        ("code", "pd.read_csv(R / 'final_stress_test.csv')[['scenario','accuracy','macro_f1','delta_macro_f1','f1_nova_3','scer']].round(4)"),
        ("code", "show(PLOTS / '27_final_stress_test.png')"),
        ("md", "Calibration and abstention of the final models:"),
        ("code", "pd.read_csv(R / 'final_abstention.csv').round(4)"),
        ("code", "show(PLOTS / '28_final_calibration_abstention.png')"),
        ("md", "Label noise: identical products with conflicting labels, near-duplicate disagreement, and high-confidence errors "
               "(with our assessment of each example):"),
        ("code", "load(R / 'label_noise_summary.json')"),
        ("code", "pd.read_csv(R / 'label_noise_examples.csv')"),
        ("code", "show(PLOTS / '29_label_noise.png')"),
    ],
}


def _execute(cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    ns: dict = {}
    outputs: list = []

    def show(path: Path) -> None:
        outputs.append(nbf.v4.new_output("display_data", data={"image/png": base64.b64encode(Path(path).read_bytes()).decode(),
                                                                "text/plain": f"<image {Path(path).name}>"}))

    def display(obj) -> None:
        data = {"text/plain": obj.to_string() if isinstance(obj, (pd.DataFrame, pd.Series)) else repr(obj)}
        if isinstance(obj, (pd.DataFrame, pd.Series)):
            data["text/html"] = obj.to_frame().to_html() if isinstance(obj, pd.Series) else obj.to_html()
        outputs.append(nbf.v4.new_output("display_data", data=data))

    ns["show"], ns["display"] = show, display
    count = 0
    for kind, src in cells:
        if kind == "md":
            nb.cells.append(nbf.v4.new_markdown_cell(src))
            continue
        count += 1
        outputs = []
        buf = io.StringIO()
        result = None
        try:
            with contextlib.redirect_stdout(buf):
                tree = ast.parse(src)
                last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
                exec(compile(tree, "<cell>", "exec"), ns)  # noqa: S102 - trusted local notebook source
                if last is not None:
                    result = eval(compile(ast.Expression(last.value), "<cell>", "eval"), ns)  # noqa: S307
        except Exception:  # keep the error visible in the notebook, like Jupyter does
            buf.write(traceback.format_exc())
        out = []
        if buf.getvalue():
            out.append(nbf.v4.new_output("stream", name="stdout", text=buf.getvalue()))
        out.extend(outputs)
        if result is not None:
            data = {"text/plain": result.to_string() if isinstance(result, (pd.DataFrame, pd.Series)) else repr(result)}
            if isinstance(result, pd.DataFrame):
                data["text/html"] = result.to_html()
            out.append(nbf.v4.new_output("execute_result", data=data, execution_count=count))
        cell = nbf.v4.new_code_cell(src, execution_count=count)
        cell.outputs = out
        nb.cells.append(cell)
    return nb


def main() -> None:
    NB_DIR.mkdir(exist_ok=True)
    prev = Path.cwd()
    os.chdir(NB_DIR)  # cells use ../results like a Jupyter session started in notebooks/
    try:
        for name, cells in NOTEBOOKS.items():
            nb = _execute(cells)
            errors = sum("Traceback" in o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.outputs)
            nbf.write(nb, name)
            print(f"{name}: {sum(c.cell_type == 'code' for c in nb.cells)} code cells executed, errors={errors}")
    finally:
        os.chdir(prev)


if __name__ == "__main__":
    main()
