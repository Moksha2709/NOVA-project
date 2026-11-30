| stage | model | train_rows | val_macro_f1 | macro_f1 | accuracy | weighted_f1 | roc_auc_ovr_macro | f1_nova_1 | f1_nova_2 | f1_nova_3 | f1_nova_4 | train_time_sec | inference_time_sec | selected_by_val |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 Required benchmark (200k) | LightGBM | 200000 | 0.9198 | 0.9152 | 0.9402 | 0.9403 | 0.9904 | 0.894 | 0.9267 | 0.8718 | 0.9682 | 51.0 | 1.01 | YES |
| S1 Required benchmark (200k) | Ensemble (Soft-Voting) | 200000 | 0.9181 | 0.9123 | 0.9376 | 0.938 | 0.9899 | 0.8884 | 0.9273 | 0.8666 | 0.967 | 230.7 | 1.32 |  |
| S1 Required benchmark (200k) | XGBoost | 200000 | 0.9164 | 0.9114 | 0.9356 | 0.9364 | 0.9902 | 0.8863 | 0.9296 | 0.8645 | 0.9652 | 106.9 | 0.16 |  |
| S1 Required benchmark (200k) | Random Forest (Tuned) | 200000 | 0.9107 | 0.8994 | 0.9287 | 0.929 | 0.987 | 0.8706 | 0.9173 | 0.8476 | 0.9622 | 22.0 | 0.13 |  |
| S1 Required benchmark (200k) | CatBoost | 200000 | 0.8993 | 0.898 | 0.9277 | 0.9279 | 0.9873 | 0.8705 | 0.9161 | 0.8438 | 0.9618 | 50.8 | 0.02 |  |
| S1 Required benchmark (200k) | Gradient Boosting (sklearn) | 200000 | 0.8985 | 0.8919 | 0.9217 | 0.922 | 0.9859 | 0.8636 | 0.9163 | 0.8302 | 0.9576 | 292.0 | 0.51 |  |
| S1 Required benchmark (200k) | Logistic Regression (No PCA) | 200000 | 0.8906 | 0.877 | 0.9134 | 0.9143 | 0.983 | 0.8412 | 0.9005 | 0.8094 | 0.9567 | 7.5 | 0.03 |  |
| S1 Required benchmark (200k) | Decision Tree (Tuned) | 200000 | 0.89 | 0.8768 | 0.9108 | 0.9115 | 0.9772 | 0.8316 | 0.915 | 0.8072 | 0.9533 | 8.0 | 0.01 |  |
| S1 Required benchmark (200k) | PCA (95% Var) + Logistic Regression | 200000 | 0.8894 | 0.8731 | 0.9106 | 0.9114 | 0.9816 | 0.8354 | 0.9004 | 0.801 | 0.9556 | 9.7 | 0.04 |  |
| S1 Required benchmark (200k) | AdaBoost | 200000 | 0.8745 | 0.863 | 0.899 | 0.8998 | 0.9684 | 0.8287 | 0.8952 | 0.7838 | 0.9441 | 215.1 | 0.67 |  |
| S1 Required benchmark (200k) | Majority Baseline | 200000 | 0.1976 | 0.1976 | 0.6536 | 0.5167 | 0.5 | 0.0 | 0.0 | 0.0 | 0.7906 | 0.0 | 0.0 |  |
| S3 Hybrid, packaging-only (200k) | Text-Informed CatBoost | 200000 | 0.943 | 0.9434 | 0.9632 | 0.963 | 0.9945 | 0.9269 | 0.9465 | 0.9169 | 0.9832 | 45.9 | 0.01 |  |
| S3 Hybrid, packaging-only (200k) | Text-Informed XGBoost | 200000 | 0.9455 | 0.9428 | 0.963 | 0.9628 | 0.9947 | 0.9266 | 0.9448 | 0.917 | 0.983 | 39.3 | 0.1 |  |
| S3 Hybrid, packaging-only (200k) | Hybrid 5-Model Blend | 200000 | 0.9469 | 0.9428 | 0.9632 | 0.963 | 0.9942 | 0.9263 | 0.9435 | 0.9181 | 0.9832 | 418.4 | 5.12 |  |
| S3 Hybrid, packaging-only (200k) | Hybrid 5-Model Blend + ClassMultipliers | 200000 | 0.9454 | 0.9424 | 0.9626 | 0.9625 | 0.9942 | 0.9272 | 0.9435 | 0.9162 | 0.9828 | 418.4 | 5.12 |  |
| S3 Hybrid, packaging-only (200k) | Text-Informed LightGBM | 200000 | 0.9494 | 0.9415 | 0.9624 | 0.9623 | 0.9947 | 0.9237 | 0.9429 | 0.916 | 0.9831 | 24.7 | 0.26 | YES |
| S3 Hybrid, packaging-only (200k) | Text-Informed PyTorch MLP | 200000 | 0.941 | 0.9387 | 0.96 | 0.9599 | 0.9919 | 0.9222 | 0.9401 | 0.9109 | 0.9815 | 109.3 | 0.03 |  |
| S3 Hybrid, packaging-only (200k) | Branch A Text (Word+Char Calibrated LinearSVC) | 200000 | 0.9236 | 0.9216 | 0.9542 | 0.954 | 0.9908 | 0.9083 | 0.8949 | 0.9024 | 0.981 | 171.3 | 4.72 |  |
| S4 Hybrid, +category/country (200k) | Text-Informed XGBoost | 200000 | 0.9661 | 0.9685 | 0.9754 | 0.9753 | 0.9977 | 0.9598 | 0.9872 | 0.9408 | 0.9864 | 45.3 | 0.13 |  |
| S4 Hybrid, +category/country (200k) | Text-Informed LightGBM | 200000 | 0.9678 | 0.9677 | 0.9745 | 0.9744 | 0.9978 | 0.9579 | 0.9877 | 0.9397 | 0.9856 | 29.8 | 0.31 | YES |
| S4 Hybrid, +category/country (200k) | Hybrid 5-Model Blend + ClassMultipliers | 200000 | 0.9661 | 0.9675 | 0.9746 | 0.9744 | 0.9969 | 0.9589 | 0.9854 | 0.9401 | 0.9856 | 423.4 | 5.21 |  |
| S4 Hybrid, +category/country (200k) | Hybrid 5-Model Blend | 200000 | 0.9658 | 0.9673 | 0.9744 | 0.9743 | 0.9969 | 0.9583 | 0.9859 | 0.9396 | 0.9856 | 423.4 | 5.21 |  |
| S4 Hybrid, +category/country (200k) | Text-Informed PyTorch MLP | 200000 | 0.9653 | 0.9643 | 0.9724 | 0.9723 | 0.9966 | 0.9533 | 0.9833 | 0.9361 | 0.9846 | 91.8 | 0.03 |  |
| S4 Hybrid, +category/country (200k) | Text-Informed CatBoost | 200000 | 0.9621 | 0.963 | 0.9724 | 0.9723 | 0.9973 | 0.951 | 0.9806 | 0.9352 | 0.9853 | 53.5 | 0.01 |  |
| S4 Hybrid, +category/country (200k) | Branch A Text (Word+Char Calibrated LinearSVC) | 200000 | 0.9236 | 0.9216 | 0.9542 | 0.954 | 0.9908 | 0.9083 | 0.8949 | 0.9024 | 0.981 | 171.3 | 4.72 |  |
| S5 Hybrid, +category/country +tag-text (200k) | Text-Informed XGBoost | 200000 | 0.9682 | 0.9692 | 0.9742 | 0.9742 | 0.9978 | 0.9604 | 0.9934 | 0.9382 | 0.9848 | 43.1 | 0.1 |  |
| S5 Hybrid, +category/country +tag-text (200k) | Text-Informed LightGBM | 200000 | 0.9694 | 0.9691 | 0.9744 | 0.9743 | 0.9978 | 0.9594 | 0.9925 | 0.9396 | 0.9849 | 26.4 | 0.27 |  |
| S5 Hybrid, +category/country +tag-text (200k) | Hybrid 5-Model Blend | 200000 | 0.9695 | 0.969 | 0.974 | 0.974 | 0.9974 | 0.9604 | 0.993 | 0.9378 | 0.9846 | 410.9 | 5.19 | YES |
| S5 Hybrid, +category/country +tag-text (200k) | Hybrid 5-Model Blend + ClassMultipliers | 200000 | 0.9691 | 0.9689 | 0.9739 | 0.9738 | 0.9974 | 0.96 | 0.9938 | 0.9375 | 0.9845 | 410.9 | 5.19 |  |
| S5 Hybrid, +category/country +tag-text (200k) | Text-Informed CatBoost | 200000 | 0.9678 | 0.9682 | 0.9732 | 0.9732 | 0.9976 | 0.959 | 0.9943 | 0.9353 | 0.9842 | 52.9 | 0.02 |  |
| S5 Hybrid, +category/country +tag-text (200k) | Text-Informed PyTorch MLP | 200000 | 0.9677 | 0.9677 | 0.9727 | 0.9727 | 0.997 | 0.9582 | 0.993 | 0.9361 | 0.9834 | 76.3 | 0.03 |  |
| S5 Hybrid, +category/country +tag-text (200k) | Branch A Text (Word+Char Calibrated LinearSVC) | 200000 | 0.9589 | 0.96 | 0.9667 | 0.9666 | 0.995 | 0.9463 | 0.9904 | 0.9233 | 0.98 | 180.4 | 4.77 |  |
| S6 Hybrid, S5 + name/brand/labels/language (200k) | Text-Informed LightGBM | 200000 | 0.9703 | 0.9699 | 0.9748 | 0.9748 | 0.9978 | 0.9615 | 0.993 | 0.9401 | 0.985 | 30.3 | 0.27 | YES |
| S6 Hybrid, S5 + name/brand/labels/language (200k) | Text-Informed XGBoost | 200000 | 0.9694 | 0.9694 | 0.9747 | 0.9746 | 0.9978 | 0.9597 | 0.993 | 0.9396 | 0.9852 | 46.9 | 0.1 |  |
| S6 Hybrid, S5 + name/brand/labels/language (200k) | Hybrid 5-Model Blend + ClassMultipliers | 200000 | 0.9698 | 0.9692 | 0.9743 | 0.9742 | 0.9974 | 0.9602 | 0.9934 | 0.9386 | 0.9848 | 438.1 | 5.2 |  |
| S6 Hybrid, S5 + name/brand/labels/language (200k) | Hybrid 5-Model Blend | 200000 | 0.9698 | 0.9688 | 0.974 | 0.9739 | 0.9974 | 0.96 | 0.9925 | 0.9379 | 0.9846 | 438.1 | 5.2 |  |
| S6 Hybrid, S5 + name/brand/labels/language (200k) | Text-Informed CatBoost | 200000 | 0.9671 | 0.968 | 0.9732 | 0.9732 | 0.9975 | 0.9583 | 0.9943 | 0.9353 | 0.9843 | 55.6 | 0.02 |  |
| S6 Hybrid, S5 + name/brand/labels/language (200k) | Text-Informed PyTorch MLP | 200000 | 0.9673 | 0.966 | 0.9716 | 0.9716 | 0.9968 | 0.9564 | 0.9917 | 0.9327 | 0.9832 | 92.0 | 0.03 |  |
| S6 Hybrid, S5 + name/brand/labels/language (200k) | Branch A Text (Word+Char Calibrated LinearSVC) | 200000 | 0.9589 | 0.96 | 0.9667 | 0.9666 | 0.995 | 0.9463 | 0.9904 | 0.9233 | 0.98 | 180.4 | 4.77 |  |
| R1 70k reference: required benchmark | XGBoost | 70000 | 0.9067 | 0.9036 | 0.9312 | 0.9315 | 0.9887 | 0.8779 | 0.9236 | 0.849 | 0.964 | 38.2 | 0.11 |  |
| R1 70k reference: required benchmark | Ensemble (Soft-Voting) | 70000 | 0.9092 | 0.9013 | 0.9307 | 0.9311 | 0.988 | 0.8698 | 0.9209 | 0.8496 | 0.9648 | 103.7 | 1.46 | YES |
| R1 70k reference: required benchmark | LightGBM | 70000 | 0.9071 | 0.8994 | 0.9292 | 0.9299 | 0.9881 | 0.8677 | 0.9182 | 0.8478 | 0.9641 | 33.8 | 1.1 |  |
| R1 70k reference: required benchmark | Random Forest (Tuned) | 70000 | 0.9005 | 0.8931 | 0.9236 | 0.9238 | 0.9849 | 0.8643 | 0.9149 | 0.8335 | 0.9595 | 4.8 | 0.22 |  |
| R1 70k reference: required benchmark | CatBoost | 70000 | 0.8986 | 0.8928 | 0.9228 | 0.923 | 0.986 | 0.8632 | 0.9176 | 0.832 | 0.9586 | 26.9 | 0.02 |  |
| R1 70k reference: required benchmark | Gradient Boosting (sklearn) | 70000 | 0.8865 | 0.881 | 0.9154 | 0.9155 | 0.9839 | 0.8449 | 0.9113 | 0.8113 | 0.9565 | 84.7 | 0.46 |  |
| R1 70k reference: required benchmark | Logistic Regression (No PCA) | 70000 | 0.8888 | 0.8716 | 0.9097 | 0.9106 | 0.9818 | 0.8347 | 0.8961 | 0.8007 | 0.955 | 3.7 | 0.02 |  |
| R1 70k reference: required benchmark | PCA (95% Var) + Logistic Regression | 70000 | 0.8884 | 0.8694 | 0.9082 | 0.9092 | 0.9806 | 0.827 | 0.8972 | 0.7988 | 0.9545 | 4.0 | 0.04 |  |
| R1 70k reference: required benchmark | Decision Tree (Tuned) | 70000 | 0.8765 | 0.8677 | 0.9052 | 0.9062 | 0.972 | 0.828 | 0.8949 | 0.7979 | 0.9501 | 1.8 | 0.01 |  |
| R1 70k reference: required benchmark | AdaBoost | 70000 | 0.8746 | 0.8591 | 0.8958 | 0.8963 | 0.9669 | 0.8323 | 0.8885 | 0.7741 | 0.9416 | 63.1 | 0.56 |  |
| R1 70k reference: required benchmark | Majority Baseline | 70000 | 0.1976 | 0.1976 | 0.6536 | 0.5167 | 0.5 | 0.0 | 0.0 | 0.0 | 0.7906 | 0.0 | 0.0 |  |
| R2 70k reference: hybrid, packaging-only | Hybrid 5-Model Blend + ThresholdAdj | 70000 | 0.9358 | 0.9331 | 0.9556 | 0.9555 | 0.9921 | 0.9132 | 0.9393 | 0.901 | 0.9791 | 131.5 | 1.64 |  |
| R2 70k reference: hybrid, packaging-only | Text-Informed XGBoost | 70000 | 0.936 | 0.9329 | 0.9551 | 0.9549 | 0.9931 | 0.9134 | 0.9412 | 0.8984 | 0.9787 | 34.0 | 0.16 |  |
| R2 70k reference: hybrid, packaging-only | Hybrid 5-Model Blend (Text+LGBM+XGB+CB+MLP) | 70000 | 0.9377 | 0.9327 | 0.9552 | 0.955 | 0.9921 | 0.9122 | 0.9402 | 0.8994 | 0.9788 | 131.5 | 1.64 |  |
| R2 70k reference: hybrid, packaging-only | Text-Informed LightGBM | 70000 | 0.9377 | 0.9318 | 0.9548 | 0.9546 | 0.993 | 0.9107 | 0.9399 | 0.898 | 0.9788 | 25.6 | 1.15 | YES |
| R2 70k reference: hybrid, packaging-only | Text-Informed CatBoost | 70000 | 0.9372 | 0.9312 | 0.954 | 0.9538 | 0.9926 | 0.9088 | 0.9413 | 0.8965 | 0.9782 | 40.9 | 0.02 |  |
| R2 70k reference: hybrid, packaging-only | Hierarchical 2-Stage LGBM | 70000 | 0.9364 | 0.9309 | 0.954 | 0.9538 | 0.9925 | 0.91 | 0.9393 | 0.896 | 0.9784 | 4193.1 |  |  |
| R2 70k reference: hybrid, packaging-only | Text-Informed PyTorch MLP | 70000 | 0.9342 | 0.9306 | 0.9536 | 0.9534 | 0.9907 | 0.9109 | 0.9381 | 0.8958 | 0.9777 | 23.9 | 0.04 |  |
| R2 70k reference: hybrid, packaging-only | Hybrid Soft-Voting (Text + Struct LGBM) | 70000 | 0.9273 | 0.9243 | 0.9488 | 0.9487 | 0.9902 | 0.9057 | 0.9301 | 0.887 | 0.9746 | 40.3 | 1.31 |  |
| R2 70k reference: hybrid, packaging-only | Branch B: Enhanced Structured LightGBM | 70000 | 0.9091 | 0.9085 | 0.9338 | 0.934 | 0.9886 | 0.8902 | 0.9271 | 0.8523 | 0.9645 | 33.2 | 1.05 |  |
| R2 70k reference: hybrid, packaging-only | Branch A: Text_Word50k_Char50k_CalibratedLinearSVC | 70000 | 0.911 | 0.9053 | 0.944 | 0.9436 | 0.9876 | 0.8903 | 0.8765 | 0.8778 | 0.9765 | 7.1 | 0.26 |  |
