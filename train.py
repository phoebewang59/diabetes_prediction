import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

# Import custom functions from preprocess.py
from preprocess import load_and_clean_data, engineer_features, prepare_model_arrays

def decision_science_pipeline(X_train, X_test, y_train, y_test, feature_names):
    """
    Logistic Regression for Casual Inference and Odds Ratios
    Trains a Logistic Regression model and extracts interpretability metrics.

    Trains and evaluates.
    """
    # Initialize the model with L2 regularization to prevent overfitting
    lr_model = LogisticRegression(random_state=42, max_iter=1000)
    lr_model.fit(X_train, y_train)

    # Make predictions
    y_pred = lr_model.predict(X_test)
    y_prob = lr_model.predict_proba(X_test)[:, 1] # Probability estimates for the positive class

    print("\n==============MODEL PERFORMANCE=======================")
    print(f"Test Accuracy: {accuracy_score(y_test, y_pred): .4f}")
    print(f" ROC AUC Score: {roc_auc_score(y_test, y_prob): .4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    # Odd Ratios
    print("\n==============CLINICAL INSIGHTS (ODDS RATIOS)=======================")
    coefficients = lr_model.coef_[0]

    # Calculate odds ratios: e^coefficient
    odds_ratios = np.exp(coefficients)

    # Pair feature names with their corresponding odds ratios
    insights_df = pd.DataFrame({
        'Feature': feature_names,
        'Coefficient': coefficients,
        'Odds Ratio': odds_ratios
    }).sort_values(by='Odds Ratio', ascending=False)

    print(insights_df.to_string(index=False))
    return lr_model

def ml_engineering_pipeline(X_train, X_test, y_train, y_test):
    """
    Random Forest for Maximu Prediction Power & Production Deployment.
    
    Training Random Forest for Production Optimization
    """
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)

    # Evaluate performance
    y_pred = rf_model.predict(X_test)
    y_prob = rf_model.predict_proba(X_test)[:, 1]

    print("\n================ PRODUCTION MODEL PERFORMANCE ================")
    print(f"Random Forest Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Random Forest ROC AUC Score: {roc_auc_score(y_test, y_prob):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    return rf_model

if __name__ == "__main__":

    data_path = "data/diabetes.csv"

    # 1. Pipeline exeecution from preprocess.py
    cleaned_df = load_and_clean_data(data_path)
    featured_df = engineer_features(cleaned_df)
    X_train, X_test, y_train, y_test, feature_names = prepare_model_arrays(featured_df)

    # 2. Execution of model training and extraction of insights
    # Logistic Regression model
    lr_model = decision_science_pipeline(X_train, X_test, y_train, y_test, feature_names)
    rf_model = ml_engineering_pipeline(X_train, X_test, y_train, y_test)