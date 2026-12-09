"""Train Custom CNN on the frozen split. See python train_custom_cnn.py --help."""
import argparse
from train_models import train_seeds

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    train_seeds("custom_cnn", seeds=args.seeds, cnn_epochs=args.epochs)
