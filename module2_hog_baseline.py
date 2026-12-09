"""Compat entry point for manifest-based HOG + kNN/SVM baselines."""

from evaluate_models import run_evaluation

if __name__ == "__main__":
    run_evaluation(train_baselines=True)
