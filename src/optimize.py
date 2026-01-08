import os
import optuna
import mlflow
import mlflow.xgboost
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Import local modules
from src.data_loader import load_and_split_data
from src.objective import objective
from src.evaluate import evaluate_results  # <--- NEW IMPORT

def run_optimization():
    # 1. Setup Environment
    # Ensure outputs directory exists
    os.makedirs("outputs", exist_ok=True)
    
    # Set MLflow tracking URI [cite: 218]
    mlflow.set_tracking_uri("file://" + os.path.abspath("outputs/mlruns"))
    mlflow.set_experiment("optuna-xgboost-optimization") # [cite: 206]

    # 2. Load Data [cite: 63]
    X_train, X_test, y_train, y_test = load_and_split_data()

    # 3. Setup Optuna Study
    storage_name = "sqlite:///outputs/optuna_study.db"
    study_name = "xgboost-housing-optimization"
    
    # Pruner configuration [cite: 199]
    pruner = optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=5)

    study = optuna.create_study(
        study_name=study_name,
        storage=storage_name,
        load_if_exists=True,
        direction="maximize",
        pruner=pruner,
        sampler=optuna.samplers.TPESampler(seed=42) # [cite: 202]
    )

    # 4. Run Optimization [cite: 199]
    print("Starting optimization...")
    func = lambda trial: objective(trial, X_train, y_train)
    study.optimize(func, n_trials=100, n_jobs=2)

    # 5. Best Model Evaluation & Logging
    best_params = study.best_params
    best_params['random_state'] = 42
    
    print(f"Best params found: {best_params}")

    # Train final model
    final_model = XGBRegressor(**best_params)
    final_model.fit(X_train, y_train)

    # Predictions
    y_pred = final_model.predict(X_test)
    test_mse = mean_squared_error(y_test, y_pred)
    test_rmse = np.sqrt(test_mse)
    test_r2 = r2_score(y_test, y_pred)

    # Create final MLflow run for best model [cite: 210]
    with mlflow.start_run(run_name="Best Model"):
        mlflow.log_params(best_params)
        mlflow.log_metric("test_mse", test_mse)
        mlflow.log_metric("test_rmse", test_rmse)
        mlflow.log_metric("test_r2", test_r2)
        
        mlflow.set_tag("best_model", "true") # [cite: 210]
        
        # Log model artifact [cite: 212]
        mlflow.xgboost.log_model(final_model, artifact_path="model")
        
        # Generate and save visualizations [cite: 213]
        fig_history = optuna.visualization.matplotlib.plot_optimization_history(study)
        plt.tight_layout()
        plt.savefig("outputs/optimization_history.png")
        mlflow.log_artifact("outputs/optimization_history.png")
        
        fig_importance = optuna.visualization.matplotlib.plot_param_importances(study)
        plt.tight_layout()
        plt.savefig("outputs/param_importance.png")
        mlflow.log_artifact("outputs/param_importance.png")

    print("Optimization complete. Visualizations saved.")
    
    # 6. Generate Results JSON 
    print("Generating results.json...")
    evaluate_results()

if __name__ == "__main__":
    run_optimization()