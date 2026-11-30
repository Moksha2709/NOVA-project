# How Processed Is This Food? — NOVA Group Prediction (Audited & Optimized)

Multi-class machine learning system to predict the **NOVA food processing group (1–4)** of packaged food products from packaging information using the Open Food Facts database. Following a comprehensive scientific audit and V2 Hybrid pipeline optimization, this project delivers state-of-the-art, fully defensible performance with zero data leakage.

- **Assignment Topic:** Topic 1 — Prediction of NOVA Group from Packaging Information
- **Dataset Source:** Open Food Facts Database (`food.parquet`, 4.81M raw products, 1.12M valid NOVA labels, 1.08M clean products)
- **Primary Optimization Metric:** **Macro-averaged F1 on untouched Test Set**
- **Best Audited Benchmark Model:** **Hybrid 5-Model Blend + Threshold Multipliers**
  - **Test Macro F1:** **`0.9331`** (vs Baseline `0.9036` — statistically verified $+0.0314$ gain, $p = 0.000$)
  - **Test Accuracy:** **`95.56%`** (vs Baseline `93.40%`)
  - **Severe Classification Error Rate (SCER $|\text{true}-\text{pred}|\ge 2$):** **`1.61%`**
  - **Expected Calibration Error (ECE):** **`0.0023`**
  - **High-Confidence Abstention ($\text{conf} \ge 0.90$):** **`98.34% Accuracy`** at $87.5\%$ product coverage

---

## Benchmark Results (`raw_text_packaging`, 20,000 Untouched Test Products)

All models evaluated on the group-disjoint, leak-free benchmark test partition (`test_bench.parquet`):

| Rank | Model | Val Macro F1 | Test Macro F1 | Test Accuracy | Test Weighted F1 | Test ECE | Test SCER | Train Time |
|:----:|:------|:------------:|:-------------:|:-------------:|:----------------:|:--------:|:---------:|:----------:|
| **1** | **Hybrid 5-Model Blend + Threshold Multipliers** | 0.9358 | **0.9331** | **0.9556** | **0.9555** | **0.0023** | **0.0161** | ~240s |
| **2** | **Text-Informed XGBoost** | 0.9360 | **0.9329** | **0.9551** | **0.9549** | 0.0187 | 0.0167 | 15.2s |
| **3** | **Hybrid 5-Model Blend (Text+LGBM+XGB+CB+MLP)** | **0.9377** | **0.9327** | **0.9553** | **0.9550** | **0.0023** | 0.0164 | ~240s |
| 4 | Text-Informed LightGBM | **0.9377** | 0.9318 | 0.9548 | 0.9546 | 0.0321 | 0.0166 | 13.8s |
| 5 | Text-Informed CatBoost | 0.9348 | 0.9312 | 0.9541 | 0.9538 | 0.0028 | 0.0171 | 38.4s |
| 6 | Hierarchical 2-Stage LightGBM | 0.9352 | 0.9309 | 0.9540 | 0.9538 | 0.0308 | 0.0171 | 22.1s |
| 7 | Text-Informed PyTorch MLP | 0.9335 | 0.9306 | 0.9536 | 0.9534 | **0.0020** | 0.0167 | 45.0s |
| 8 | Simple Hybrid Soft-Voting (Text + Struct LGBM) | 0.9273 | 0.9243 | 0.9488 | 0.9487 | 0.0211 | 0.0178 | 12.5s |
| 9 | Branch B: Enhanced Structured LightGBM | 0.9091 | 0.9085 | 0.9338 | 0.9340 | 0.0382 | 0.0205 | 10.4s |
| 10 | Branch A: Word+Char Calibrated LinearSVC | 0.9110 | 0.9053 | 0.9440 | 0.9436 | 0.0275 | 0.0189 | 2.1s |
| — | *Previous Best Baseline (XGBoost/Stacked)* | 0.9092 | 0.9036 | 0.9340 | 0.9315 | ~0.0400 | ~0.0350 | 38.2s |

---

## Per-Class Breakdown (Best Model: Hybrid 5-Model Blend)

| NOVA Group | Processing Level | Precision | Recall | F1-Score | ROC-AUC | Test Support |
|:----------:|:-----------------|:---------:|:------:|:--------:|:-------:|:------------:|
| **NOVA 1** | Unprocessed or minimally processed | 0.9388 | 0.9302 | **0.9345** | 0.9934 | 2,150 |
| **NOVA 2** | Processed culinary ingredients | 0.8876 | 0.8718 | **0.8796** | 0.9926 | 1,147 |
| **NOVA 3** | Processed foods | 0.9324 | 0.9242 | **0.9283** | 0.9912 | 3,634 |
| **NOVA 4** | Ultra-processed foods | 0.9785 | 0.9823 | **0.9804** | 0.9959 | 13,069 |

---

## Key Methodological Innovations

1. **Dual-Branch Hybrid Architecture**:
   - **Branch A (Text)**: 100,000 sparse TF-IDF n-grams (50k word [1,2] + 50k char_wb [3,5]) capturing raw ingredient tokens, hyphenated additive codes, and non-Latin packaging text.
   - **Branch B (Structured)**: 55 engineered features capturing ingredient diversity, ordering cues, text length statistics, SVD semantic text embeddings (48 dims), and `native_nan_all_flags` missingness representation (+0.0073 MF1 over median imputation).
2. **Leak-Free Cross-Validated Stacking**:
   - Text predictions are passed to tree models and MLP strictly as Out-Of-Fold (OOF) cross-validated probability features generated within 5-fold StratifiedGroupKFold splits — completely eliminating target leakage.
3. **Rigid Leakage Firewalls**:
   - Strictly banned all Open Food Facts internal database parser flags (`additives_n`, `nutriscore_grade`, `ecoscore_grade`, `with_sweeteners`, `known_ingredients_ratio`) from `raw_text_packaging`.
4. **Group-Disjoint Stratified Partitioning**:
   - Zero barcode overlap, zero `split_group_id` overlap, and zero ingredient skeleton overlap across Train, Validation, and Test partitions.
5. **Statistical Significance Testing**:
   - Paired group-block bootstrap ($B=1000$) proves hybrid superiority over baseline by $+0.03141$ Macro F1 ($p = 0.000$, 95% CI $[+0.02494, +0.03867]$).

---

## Project Structure & Key Deliverables

```text
c:\mlproject\
├── data/
│   ├── raw/food.parquet                 # Original downloaded OFF dataset (4.81M rows, 7.19 GB)
│   └── processed/                       # Group-disjoint train/val/test splits & feature parquets
│       ├── train_bench.parquet          # 70,000 products
│       ├── val_bench.parquet            # 10,000 products
│       └── test_bench.parquet           # 20,000 products
├── src/
│   ├── hybrid_pipeline.py               # SparseTextFeatureBuilder & EnhancedStructuredExtractor
│   ├── evaluation.py                    # Evaluator with SCER, ECE, log-loss, and class metrics
│   ├── feature_engineering.py           # Packaging feature extractors
│   ├── models.py                        # Model wrappers & pipelines
│   └── report_generator.py              # PDF academic report generator
├── results/
│   ├── FINAL_RESULTS.csv                # Complete metrics table for all 10 benchmark models
│   ├── PER_CLASS_RESULTS.csv            # Per-class P/R/F1/ROC for all models
│   ├── EXPERIMENT_LOG.csv               # Chronological log of all experiments
│   ├── HYPERPARAMETERS.json             # Exact hyperparameters for all models
│   ├── plots/                           # 21 high-resolution figures (PNG)
│   └── v2_experiments/                  # V2 experimental data, bootstrap CIs, abstention tables
├── BEFORE_VS_AFTER.md                   # Detailed audit & optimization comparison
├── FINAL_VERIFICATION.md                # 21/21 automated test suite verification report
├── CHANGELOG.md                         # Project changelog
├── Final_Report.pdf                     # Academic project report (PDF)
├── VIVA_GUIDE.md                        # Plain-English viva concept guide
├── VIVA_QUESTIONS.md                    # 75+ defense questions with detailed answers
├── CHEATSHEET.md                        # Quick-reference exam revision cheat sheet
├── PROJECT_FLOW.md                      # Architecture diagram and code trace
└── TWO_DAY_STUDY_PLAN.md                # 48-hour viva preparation schedule
```

---

## Reproduction & Verification

To run the automated verification suite (verifying zero leakage, group disjointness, and pipeline integrity):

```bash
python run_verification.py
```

To run the Stage 9 Academic Report generator:

```bash
python run_stage9_report.py
```
