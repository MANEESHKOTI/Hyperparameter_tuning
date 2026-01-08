import json
import optuna
import os
import numpy as np
from src.data_loader import load_and_split_data
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score

def evaluate_results():
    """
    Generates outputs/results.json with structured summary.
    """
    # Load Study
    storage_name = "sqlite:///outputs/optuna_study.db"
    study = optuna.load_study(
        study_name="xgboost-housing-optimization", 
        storage=storage_name
    )

    # Get Best Trial Data
    best_trial = study.best_trial
    
    # Calculate pruning stats [cite: 214]
    trials = study.trials
    n_trials_completed = len([t for t in trials if t.state == optuna.trial.TrialState.COMPLETE])
    n_trials_pruned = len([t for t in trials if t.state == optuna.trial.TrialState.PRUNED])

    # Re-evaluate best model to get test metrics (ensure consistency)
    X_train, X_test, y_train, y_test = load_and_split_data()
    
    best_params = best_trial.params
    best_params['random_state'] = 42
    
    model = XGBRegressor(**best_params)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    test_r2 = r2_score(y_test, y_pred)

    # Convert negative MSE (objective value) back to positive RMSE for reporting
    best_cv_rmse = np.sqrt(-best_trial.value)

    # Compile Results Dictionary [cite: 214]
    results = {
        "n_trials_completed": n_trials_completed,
        "n_trials_pruned": n_trials_pruned,
        "best_cv_rmse": float(best_cv_rmse),
        "test_rmse": float(test_rmse),
        "test_r2": float(test_r2),
        "best_params": best_params,
        # Calculate roughly total time (sum of duration of all trials)
        "optimization_time_seconds": sum(
            (t.datetime_complete - t.datetime_start).total_seconds() 
            for t in trials if t.datetime_complete and t.datetime_start
        )
    }

    # Write to JSON [cite: 83]
    with open("outputs/results.json", "w") as f:
        json.dump(results, f, indent=4)

    print("results.json generated successfully.")

if __name__ == "__main__":
    evaluate_results()