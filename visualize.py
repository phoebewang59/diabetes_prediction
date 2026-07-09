import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc

# Import my custom pipeline steps
from preprocess import load_and_clean_data, engineer_features, prepare_model_arrays

def generate_plots(lr_model, rf_model, X_test, y_test, feature_names):
    """
    Visualizations:
        1. Bar chart to show feature importance (Odds Ratios)
        2. ROC curve comparision
    """
    os.makedirs('graphs', exist_ok=True)

    # ----------------------------------------------------
    # PLOT 1: ODDS RATIOS (DECISION SCIENCE INSIGHTS)
    # ----------------------------------------------------
    # Extract features and calculate odds ratios (e^coef)
    odds_ratios = np.exp(lr_model.coef_[0])
    insights_df = pd.DataFrame({
        'Feature': feature_names,
        'Odds Ratio': odds_ratios
    }).sort_values(by='Odds Ratio', ascending=False)

    # Set up styling
    plt.figure(figsize=(10,6))
    sns.set_theme(style="whitegrid")

    # Generate horizontal bar chart
    # using a color palette to show strong risk factors in darker colors
    ax = sns.barplot(
        x = 'Odds Ratio',
        y = 'Feature',
        data = insights_df,
        palette="coolwarm_r",
        hue='Feature',
        legend=False
    )

    # Add a vertical reference line at Odds Ratio = 1.0 (neutral impact line)
    plt.axvline(x=1.0, color='red', linestyle='--', linewidth=1.5, label='Baseline (No Impact)')

    # Title and labels 
    plt.title('Clinical Risk Analysis: Clinical Feature Odds Ratios', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Odds Ratio (Multiplier on Risk of Diabetes)', fontsize=12)
    plt.ylabel('Physiological / Engineered Feature', fontsize=12)
    plt.legend(loc='lower right')
    
    plt.tight_layout()
    plt.savefig('graphs/odds_ratios.png', dpi=300)
    plt.close()

    # ----------------------------------------------------
    # PLOT 2: ROC CURVE COMPARISON (ML PRODUCTION PERFORMANCE)
    # ----------------------------------------------------
    # Get predicted probabilities for the positive class (column index 1)
    lr_probs = lr_model.predict_proba(X_test)[:, 1]
    rf_probs = rf_model.predict_proba(X_test)[:, 1]

    # Compute False Positive Rates, True Positive Rates, and Area Under the Curves
    fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_probs)
    roc_auc_lr = auc(fpr_lr, tpr_lr)

    fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_probs)
    roc_auc_rf = auc(fpr_rf, tpr_rf)

    # Plotting both curves
    plt.figure(figsize=(8, 6))

    plt.plot(fpr_rf, tpr_rf, color='darkorange', lw=2, label=f'Random Forest (AUC = {roc_auc_rf:.3f})')
    plt.plot(fpr_lr, tpr_lr, color='navy', lw=2, linestyle='-.', label=f'Logistic Regression (AUC = {roc_auc_lr:.3f})')
    
    # Diagonal baseline reference line (Represents 50/50 random guessing)
    plt.plot([0, 1], [0, 1], color='gray', linestyle='--')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
    plt.ylabel('True Positive Rate (Sensitivity / Recall)', fontsize=12)
    plt.title('Model Performance Comparison: ROC Curves', fontsize=14, fontweight='bold', pad=15)
    plt.legend(loc="lower right", fontsize=11)
    
    plt.tight_layout()
    plt.savefig('graphs/roc_curve.png', dpi=300)
    plt.close()

if __name__ == "__main__":
    from train import decision_science_pipeline, ml_engineering_pipeline

    data_path = "data/diabetes.csv"
    try:
        clean_df = load_and_clean_data(data_path)
        featured_df = engineer_features(clean_df)
        X_train, X_test, y_train, y_test, feature_names = prepare_model_arrays(featured_df)

        # Train models locally for isolated testing
        lr_model = decision_science_pipeline(X_train, X_test, y_train, y_test, feature_names)
        rf_model = ml_engineering_pipeline(X_train, X_test, y_train, y_test)

        # Generate plots
        generate_plots(lr_model, rf_model, X_test, y_test, feature_names)
    except FileNotFoundError:
        print(f"{data_path} not found.")