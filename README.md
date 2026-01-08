# Automated Hyperparameter Optimization Pipeline

## Project Overview
This project implements a production-grade automated hyperparameter optimization pipeline for the California Housing dataset using XGBoost, Optuna, and MLflow. It demonstrates advanced MLOps practices including automated search space exploration, pruning strategies, experiment tracking, and containerized execution.

**Key Objectives:**
- Systematically optimize XGBoost hyperparameters using Optuna.
- Implement efficient pruning (MedianPruner) to save computational resources.
- Track all experiments and artifacts using MLflow.
- Ensure full reproducibility via Docker and fixed random seeds.

## Docker Setup & Execution
The entire pipeline is containerized for ease of execution.

### Prerequisites
- Docker installed on your machine.

### Build and Run
1. **Build the Docker image:**
   ```bash
   docker build -t optuna-mlflow-pipeline .