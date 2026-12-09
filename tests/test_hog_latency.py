"""HOG latency includes feature extraction as well as classification."""

import numpy as np
import pytest

import evaluate_models


def test_hog_evaluation_includes_feature_extraction_time(monkeypatch, tmp_path):
    class Classifier:
        classes_ = np.array([0, 1])

        def predict_proba(self, features):
            assert features.shape == (2, 4)
            return np.array([[.2, .8], [.7, .3]])

    monkeypatch.setattr(evaluate_models, "MODELS", tmp_path)
    monkeypatch.setattr(evaluate_models, "verify_checkpoint", lambda *a: {"threshold": .5})
    monkeypatch.setattr(evaluate_models.joblib, "load", lambda *a: Classifier())
    ticks = iter([1.0, 1.010])
    monkeypatch.setattr(evaluate_models.time, "perf_counter", lambda: next(ticks))

    test_data = (
        np.array([10, 11]), np.array([1, 0]),
        np.ones((2, 4)), 3.0,
    )
    _, _, indices, labels, probabilities, latency = evaluate_models._evaluate_hog(
        "hog_knn", {}, {"test": test_data}
    )
    np.testing.assert_array_equal(indices, [10, 11])
    np.testing.assert_array_equal(labels, [1, 0])
    np.testing.assert_allclose(probabilities, [.8, .3])
    assert latency == pytest.approx(8.0)  # 3 ms HOG + 10 ms / 2 classifier.
