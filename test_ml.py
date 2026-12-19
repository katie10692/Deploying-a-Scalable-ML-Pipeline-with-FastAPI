import pytest
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from ml.data import process_data
from ml.model import compute_model_metrics, inference, train_model

# TODO: add necessary import

CAT_FEATURES = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]


@pytest.fixture
def data():
    return pd.read_csv("data/census.csv", skipinitialspace=True).head(200)


# TODO: implement the first test. Change the function name and input as needed
def test_one(data):
    """
    # Check process_data output shapes and encoders on a sample dataset
    """
    # Your code here
    X, y, encoder, lb = process_data(
        data,
        categorical_features=CAT_FEATURES,
        label="salary",
        training=True,
    )
    assert X.shape[0] == len(data)
    assert y.shape[0] == len(data)
    assert encoder is not None
    assert lb is not None


# TODO: implement the second test. Change the function name and input as needed
def test_two(data):
    """
    # Check train_model returns RandomForestClassifier and inference matches
    """
    # Your code here
    X, y, _, _ = process_data(
        data,
        categorical_features=CAT_FEATURES,
        label="salary",
        training=True,
    )
    model = train_model(X, y)
    assert isinstance(model, RandomForestClassifier)
    preds = inference(model, X)
    assert isinstance(preds, np.ndarray)
    assert preds.shape == y.shape


# TODO: implement the third test. Change the function name and input as needed
def test_three():
    """
    # Check compute_model_metrics returns valid bounds and and expected values
    """
    # Your code here
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([0, 1, 0, 0])
    precision, recall, fbeta = compute_model_metrics(y_true, y_pred)
    assert 0.0 <= precision <= 1.0
    assert 0.0 <= recall <= 1.0
    assert 0.0 <= fbeta <= 1.0
    assert precision == pytest.approx(1.0)
    assert recall == pytest.approx(0.5)
