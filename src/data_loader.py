import pandas as pd
import ssl
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

def load_and_split_data(test_size=0.2, random_state=42):
    """
    Loads California Housing dataset and splits into train/test sets.
    Required signature: load_and_split_data(test_size=0.2, random_state=42)
    Returns: X_train, X_test, y_train, y_test
    """
    # ---------------------------------------------------------
    # CRITICAL FIX: macOS SSL Certificate Verification Bypass
    # This prevents the URLError when downloading the dataset
    # ---------------------------------------------------------
    try:
        _create_unverified_https_context = ssl._create_unverified_context
    except AttributeError:
        pass
    else:
        ssl._create_default_https_context = _create_unverified_https_context

    # Load dataset
    data = fetch_california_housing(as_frame=True)
    X = data.data
    y = data.target

    # Split data with fixed seed for reproducibility
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state
    )

    return X_train, X_test, y_train, y_test