import os
import joblib

# Import pipeline
from preprocess import load_and_clean_data, engineer_features, prepare_model_arrays
from train import decision_science_pipeline, ml_engineering_pipeline
from visualize import generate_plots

def main():
    # Load & preprocess data
    data_path = "data/diabetes.csv"
    clean_df = load_and_clean_data(data_path)
    featured_df = engineer_features(clean_df)
    X_train, X_test, y_train, y_test, feature_names = prepare_model_arrays(featured_df)

    # Train models
    lr_model = decision_science_pipeline(X_train, X_test, y_train, y_test, feature_names)
    rf_model = ml_engineering_pipeline(X_train, X_test, y_train, y_test)

    # Save trained models for deployment
    os.makedirs("models", exist_ok=True)
    joblib.dump(lr_model, "models/logistic_model.pkl")
    joblib.dump(rf_model, "models/random_forest_model.pkl")

    # Generate plots
    generate_plots(lr_model, rf_model, X_test, y_test, feature_names)

if __name__ == "__main__":
    main()