"""Metrics must be derived from class-1 probabilities and validation-only cutoffs."""

import numpy as np
import pytest

from evaluation_metrics import bootstrap_intervals, metric_values, select_threshold


def test_metrics_use_parasitized_as_positive_class():
    measured = metric_values([0, 0, 1, 1], [.1, .9, .2, .8], .5)
    assert (measured["tn"], measured["fp"], measured["fn"], measured["tp"]) == (1, 1, 1, 1)
    for key in ("accuracy", "precision", "recall", "specificity", "f1", "roc_auc"):
        assert measured[key] == pytest.approx(.5)
    assert measured["pr_auc"] >= 0


def test_threshold_selected_from_validation_predictions_only():
    y_true = [0, 0, 1, 1]
    scores = [.1, .7, .4, .8]
    cutoff = select_threshold(y_true, scores)
    assert 0 < cutoff < 1
    assert metric_values(y_true, scores, cutoff)["f1"] == pytest.approx(.8)


@pytest.mark.parametrize("truth,scores", [
    ([0], [.2]), ([0, 1], [.2]), ([0, 1], [.2, 1.1]),
    ([0, 1], [.2, np.nan]), ([0, 2], [.1, .9]),
])
def test_invalid_validation_predictions_rejected(truth, scores):
    with pytest.raises(ValueError):
        select_threshold(truth, scores)


def test_bootstrap_repeatable_with_fixed_seed():
    truth = [0, 0, 0, 1, 1, 1]
    scores = [.1, .2, .3, .6, .7, .8]
    first = bootstrap_intervals(truth, scores, .5, seed=42, draws=40)
    assert first == bootstrap_intervals(truth, scores, .5, seed=42, draws=40)
    assert all(value is None or 0 <= value[0] <= value[1] <= 1
               for value in first.values())
    with pytest.raises(ValueError):
        bootstrap_intervals(truth, scores, .5, draws=0)


def test_missing_labels_and_scores_cannot_be_reported():
    with pytest.raises(ValueError):
        metric_values([0, 1], [.1], .5)
    with pytest.raises(ValueError):
        metric_values([0, 1], [.1, 1.1], .5)
    with pytest.raises(ValueError):
        metric_values([0, 1], [.1, .8], 2)
