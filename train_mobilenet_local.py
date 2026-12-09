"""Train the MobileNetV2 head and fine-tune on frozen splits."""

import argparse

from train_models import train_seeds


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--head-epochs", type=int, default=8)
    parser.add_argument("--fine-epochs", type=int, default=12)
    args = parser.parse_args()
    train_seeds("mobilenetv2", seeds=args.seeds,
                head_epochs=args.head_epochs, fine_epochs=args.fine_epochs)
