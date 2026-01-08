import xgboost as xgb
import mlflow
import numpy as np
from sklearn.model_selection import cross_val_score, KFold

def objective(trial, X_train, y_train):
    """
    Defines the search space and returns the optimization metric (negative MSE).
    """
    # Define hyperparameter search space [cite: 197]
    param = {
        'n_estimators': trial.suggest_int('n_estimators', 50, 300),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.001, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
        'gamma': trial.suggest_float('gamma', 0.0, 0.5),
        # Fixed parameters for reproducibility and performance
        'objective': 'reg:squarederror',
        'n_jobs': 1,  # Parallelization handled by Optuna
        'random_state': 42  # [cite: 202]
    }

    # Start an MLflow run for this trial [cite: 208]
    with mlflow.start_run(nested=True):
        # Log hyperparameters
        mlflow.log_params(param)
        mlflow.log_param("trial_number", trial.number)

        # Create model with current params
        model = xgb.XGBRegressor(**param)

        # 5-fold Cross-Validation [cite: 198]
        # Using negative MSE as scoring metric
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(model, X_train, y_train, cv=kf, scoring='neg_mean_squared_error')
        
        # Calculate metrics
        cv_mse = -scores.mean()  # Convert back to positive MSE for logging
        cv_rmse = np.sqrt(cv_mse)

        # Log metrics to MLflow
        mlflow.log_metric("cv_mse", cv_mse)
        mlflow.log_metric("cv_rmse", cv_rmse)

        # Log trial state
        mlflow.set_tag("trial_state", "COMPLETE")

    # Return negative MSE because Optuna maximizes by default 
    # (Maximizing -MSE is equivalent to Minimizing MSE) [cite: 217]
    return scores.mean()