from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import csv
import time

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from config import (
    BATCH_SIZE,
    BEST_MODEL_PATH,
    DEVICE,
    EPOCHS,
    LEARNING_RATE,
    RESULTS_DIR,
    WEIGHT_DECAY,
)
from data import get_dataloaders
from model import create_baseline_cnn, create_model


def accuracy_from_logits(outputs, labels):
    _, predicted = torch.max(outputs, 1)
    return (predicted == labels).sum().item(), labels.size(0)


def run_epoch(model, loader, criterion, optimizer=None):
    train = optimizer is not None
    model.train(train)

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        if train:
            optimizer.zero_grad(set_to_none=True)

        outputs = model(images)
        loss = criterion(outputs, labels)

        if train:
            loss.backward()
            optimizer.step()

        total_loss += loss.item()
        batch_correct, batch_total = accuracy_from_logits(outputs, labels)
        correct += batch_correct
        total += batch_total

    return total_loss / max(len(loader), 1), 100.0 * correct / max(total, 1)


@torch.no_grad()
def evaluate_model(model, loader, criterion):
    model.eval()
    return run_epoch(model, loader, criterion, optimizer=None)


def _last_history_accuracy(history_path: Path):
    if not history_path.exists():
        return 0.0, 0
    best_acc = 0.0
    last_epoch = 0
    with history_path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            best_acc = max(best_acc, float(row["val_accuracy"]))
            last_epoch = int(row["epoch"])
    return best_acc, last_epoch


def train(
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    architecture: str = "mobilenet",
    pretrained: bool = True,
    resume: bool = False,
):
    print("Using device:", DEVICE)
    print("Architecture:", architecture)

    train_loader, test_loader = get_dataloaders(batch_size)

    if architecture == "baseline":
        model = create_baseline_cnn()
        save_path = Path(BEST_MODEL_PATH).with_name("baseline_cnn.pth")
    else:
        model = create_model(pretrained=pretrained)
        save_path = BEST_MODEL_PATH

    history_path = RESULTS_DIR / "train_history.csv"
    best_accuracy = 0.0
    start_epoch = 0

    if resume and save_path.exists():
        model.load_state_dict(torch.load(save_path, map_location=DEVICE))
        best_accuracy, start_epoch = _last_history_accuracy(history_path)
        print(f"Resumed weights from {save_path}")
        print(f"Previous best validation accuracy: {best_accuracy:.2f}%")

    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    started = time.perf_counter()
    history_mode = "a" if resume and history_path.exists() else "w"

    with history_path.open(history_mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "epoch",
                "train_loss",
                "train_accuracy",
                "val_accuracy",
                "seconds",
            ],
        )
        if history_mode == "w":
            writer.writeheader()

        for epoch in range(epochs):
            epoch_number = start_epoch + epoch + 1
            progress = tqdm(
                train_loader,
                desc=f"Epoch {epoch_number}/{start_epoch + epochs}",
            )
            # tqdm wrapper still iterates the same loader; reuse run_epoch via manual loop
            model.train()
            total_loss = 0.0
            correct = 0
            total = 0

            for images, labels in progress:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)

                optimizer.zero_grad(set_to_none=True)
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                batch_correct, batch_total = accuracy_from_logits(outputs, labels)
                correct += batch_correct
                total += batch_total
                progress.set_postfix(
                    loss=f"{loss.item():.4f}",
                    acc=f"{100.0 * correct / total:.2f}%",
                )

            train_loss = total_loss / max(len(train_loader), 1)
            train_accuracy = 100.0 * correct / max(total, 1)
            _, val_accuracy = evaluate_model(model, test_loader, criterion)
            scheduler.step()

            elapsed = time.perf_counter() - started
            print(
                f"Loss: {train_loss:.4f} "
                f"Train Accuracy: {train_accuracy:.2f}% "
                f"Validation Accuracy: {val_accuracy:.2f}%"
            )

            writer.writerow(
                {
                    "epoch": epoch_number,
                    "train_loss": f"{train_loss:.4f}",
                    "train_accuracy": f"{train_accuracy:.2f}",
                    "val_accuracy": f"{val_accuracy:.2f}",
                    "seconds": f"{elapsed:.1f}",
                }
            )
            handle.flush()

            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                torch.save(model.state_dict(), save_path)
                print(f"Best model saved to {save_path}")

    print(f"Best Accuracy: {best_accuracy:.2f}%")
    return best_accuracy


def parse_args():
    parser = argparse.ArgumentParser(description="Train Efficient Edge Vision models")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument(
        "--architecture",
        choices=["mobilenet", "baseline"],
        default="mobilenet",
    )
    parser.add_argument(
        "--from-scratch",
        action="store_true",
        help="Disable ImageNet pretrained weights for MobileNetV3",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from the best saved checkpoint",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        architecture=args.architecture,
        pretrained=not args.from_scratch,
        resume=args.resume,
    )
