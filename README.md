# 🩺 Dual-Track Clinical Diabetes Risk Prediction Pipeline

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn-orange)
![License](https://img.shields.io/badge/License-MIT-green)

An end-to-end machine learning pipeline designed to predict diabetes risk using clinical risk metrics. This project implements a **dual-track architecture** balancing **high predictive performance** (Random Forest) with **clinical interpretability** (Logistic Regression & Odds Ratios) to support data-driven decision-making in healthcare settings.

---

## 📌 Business & Clinical Motivation

In clinical healthcare analytics, predictive accuracy alone is insufficient—clinicians and decision-makers require **interpretable insights** to understand *why* a model identifies a patient as high-risk. 

This pipeline addresses this tradeoff by deploying two complementary models:
1. **Statistical Track (Logistic Regression):** Quantifies individual feature impact via Odds Ratios, offering actionable, statistically grounded risk factors.
2. **Predictive Performance Track (Random Forest):** Captures non-linear feature interactions and complex clinical patterns to maximize sensitivity and overall predictive power.

---

## 🏗️ Pipeline Architecture

The project is structured modularly for clean execution, maintainability, and reproducibility:

```text
├── data/
│   └── diabetes.csv           # Raw dataset
├── src/
│   ├── preprocessing.py       # Dynamic data cleaning & feature engineering
│   ├── train.py               # Dual-track model training & evaluation
│   └── visualize.py           # Generation of ROC curves & Odds Ratio plots
├── outputs/
│   ├── models/                # Saved model binaries (.pkl)
│   └── reports/               # Generated evaluation plots & summary metrics
├── main.py                    # Master execution script
├── requirements.txt           # Project dependencies
└── README.md