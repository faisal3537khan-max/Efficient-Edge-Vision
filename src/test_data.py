from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import get_dataloaders


def main():
    train_loader, test_loader = get_dataloaders()

    print("Training batches:", len(train_loader))
    print("Testing batches:", len(test_loader))

    images, labels = next(iter(train_loader))

    print("Image shape:", tuple(images.shape))
    print("Label shape:", tuple(labels.shape))
    print("Image dtype:", images.dtype)
    print("Label dtype:", labels.dtype)


if __name__ == "__main__":
    main()
