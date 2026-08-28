"""Fine-tune the CIFAR-10 model with extra public cat photos.

Google Images cannot be scraped for training. This script uses the Oxford-IIIT
Pet dataset instead: a public research set of real cat photos originally
collected from the web (including Google Images), then cleaned and labeled.
"""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import csv
import shutil
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler
from torchvision.datasets import OxfordIIITPet
from tqdm import tqdm

from config import (
    BATCH_SIZE,
    BEST_MODEL_PATH,
    CLASS_NAMES,
    DATA_DIR,
    DEVICE,
    MODEL_DIR,
    RESULTS_DIR,
    WEIGHT_DECAY,
)
from data import get_dataloaders, get_transforms
from model import create_model

CAT_INDEX = CLASS_NAMES.index("cat")
DOG_INDEX = CLASS_NAMES.index("dog")
BACKUP_PATH = MODEL_DIR / "best_model_before_cat_finetune.pth"
HISTORY_PATH = RESULTS_DIR / "cat_finetune_history.csv"


class RemappedPetDataset(Dataset):
    """Oxford-IIIT Pet images remapped onto a CIFAR-10 class (cat or dog)."""

    def __init__(self, pet_dataset, source_bin_label, cifar_label):
        self.pet_dataset = pet_dataset
        self.cifar_label = cifar_label
        bin_labels = getattr(pet_dataset, "_bin_labels", None)
        if bin_labels is None:
            raise RuntimeError("Oxford-IIIT Pet binary labels were not found.")
        self.indices = [
            i for i, label in enumerate(bin_labels) if int(label) == source_bin_label
        ]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        image, _ = self.pet_dataset[self.indices[index]]
        return image, self.cifar_label


def build_cat_boosted_loader(batch_size: int):
    train_transform, _ = get_transforms()
    cifar_loader, test_loader = get_dataloaders(batch_size)
    cifar_train = cifar_loader.dataset

    print("Loading Oxford-IIIT Pet (public cat/dog photos from the web)...")
    cat_parts = []
    dog_parts = []
    for split in ("trainval", "test"):
        pet = OxfordIIITPet(
            root=DATA_DIR,
            split=split,
            target_types="binary-category",
            download=True,
            transform=train_transform,
        )
        cat_parts.append(RemappedPetDataset(pet, source_bin_label=0, cifar_label=CAT_INDEX))
        dog_parts.append(RemappedPetDataset(pet, source_bin_label=1, cifar_label=DOG_INDEX))
    cat_pets = ConcatDataset(cat_parts)
    dog_pets = ConcatDataset(dog_parts)
    print(f"CIFAR-10 train images: {len(cifar_train)}")
    print(f"Extra cat photos: {len(cat_pets)}")
    print(f"Extra dog photos: {len(dog_pets)}")

    combined = ConcatDataset([cifar_train, cat_pets, dog_pets])
    cifar_targets = list(cifar_train.targets)
    sample_weights = []
    for label in cifar_targets:
        if int(label) == CAT_INDEX:
            sample_weights.append(3.0)
        elif int(label) == DOG_INDEX:
            sample_weights.append(2.0)
        else:
            sample_weights.append(1.0)
    sample_weights.extend([4.0] * len(cat_pets))
    sample_weights.extend([2.0] * len(dog_pets))

    sampler = WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.double),
        num_samples=len(combined),
        replacement=True,
    )
    train_loader = DataLoader(
        combined,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=0,
        pin_memory=False,
    )
    return train_loader, test_loader, len(cat_pets), len(dog_pets)


def _history_state(history_path: Path):
    last_epoch = 0
    best_recall = -1.0
    if not history_path.exists():
        return last_epoch, best_recall
    with history_path.open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            last_epoch = int(row["epoch"])
            best_recall = max(best_recall, float(row["cat_recall"]))
    return last_epoch, best_recall


def evaluate_cifar(model, loader):
    model.eval()
    correct = 0
    total = 0
    cat_correct = 0
    cat_total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)
            predictions = torch.argmax(model(images), dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
            cats = labels == CAT_INDEX
            if cats.any():
                cat_correct += (predictions[cats] == labels[cats]).sum().item()
                cat_total += int(cats.sum().item())
    accuracy = 100.0 * correct / max(total, 1)
    recall = 100.0 * cat_correct / max(cat_total, 1)
    return accuracy, recall


def finetune(epochs: int, batch_size: int, learning_rate: float, resume: bool = False):
    print("Using device:", DEVICE)
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing {BEST_MODEL_PATH}")

    if BACKUP_PATH.exists():
        print(f"Keeping original backup at {BACKUP_PATH}")
    else:
        shutil.copy2(BEST_MODEL_PATH, BACKUP_PATH)
        print(f"Backed up current model to {BACKUP_PATH}")

    train_loader, test_loader, extra_cats, extra_dogs = build_cat_boosted_loader(
        batch_size
    )
    print(
        f"Fine-tuning with {extra_cats} extra cat photos, "
        f"{extra_dogs} extra dog photos, and CIFAR-10"
    )

    model = create_model(pretrained=False)
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE))
    model = model.to(DEVICE)

    class_weights = torch.ones(len(CLASS_NAMES), device=DEVICE)
    class_weights[CAT_INDEX] = 2.0
    class_weights[DOG_INDEX] = 1.5
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    start_epoch, best_recall_so_far = _history_state(HISTORY_PATH) if resume else (0, -1.0)
    baseline_accuracy, baseline_recall = evaluate_cifar(model, test_loader)
    if resume:
        print(
            f"Resume from epoch {start_epoch} — overall: {baseline_accuracy:.2f}%  "
            f"cat recall: {baseline_recall:.2f}%"
        )
    else:
        print(
            f"Before fine-tune — overall: {baseline_accuracy:.2f}%  "
            f"cat recall: {baseline_recall:.2f}%"
        )
    if best_recall_so_far < 0:
        best_recall_so_far = baseline_recall

    best_score = best_recall_so_far
    started = time.perf_counter()
    history_mode = "a" if resume and HISTORY_PATH.exists() else "w"

    with HISTORY_PATH.open(history_mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["epoch", "train_loss", "val_accuracy", "cat_recall", "seconds"],
        )
        if history_mode == "w":
            writer.writeheader()

        for epoch in range(epochs):
            epoch_number = start_epoch + epoch + 1
            model.train()
            total_loss = 0.0
            progress = tqdm(
                train_loader,
                desc=f"Cat fine-tune {epoch_number}/{start_epoch + epochs}",
            )
            for images, labels in progress:
                images = images.to(DEVICE)
                labels = labels.to(DEVICE)
                optimizer.zero_grad(set_to_none=True)
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                progress.set_postfix(loss=f"{loss.item():.4f}")

            scheduler.step()
            val_accuracy, recall = evaluate_cifar(model, test_loader)
            elapsed = time.perf_counter() - started
            print(
                f"Val Accuracy: {val_accuracy:.2f}%  "
                f"Cat recall: {recall:.2f}%  "
                f"(best cat {best_score:.2f}%)"
            )
            writer.writerow(
                {
                    "epoch": epoch_number,
                    "train_loss": f"{total_loss / max(len(train_loader), 1):.4f}",
                    "val_accuracy": f"{val_accuracy:.2f}",
                    "cat_recall": f"{recall:.2f}",
                    "seconds": f"{elapsed:.1f}",
                }
            )
            handle.flush()

            extra_path = MODEL_DIR / "best_model_cat_finetune.pth"
            torch.save(model.state_dict(), extra_path)
            if val_accuracy >= 94.5 and recall > best_score:
                best_score = recall
                torch.save(model.state_dict(), BEST_MODEL_PATH)
                print(f"Saved improved cat model to {BEST_MODEL_PATH}")
            else:
                print(
                    f"Kept previous best cat recall {best_score:.2f}%. "
                    f"Latest checkpoint: {extra_path}"
                )

    print(f"Original 30-epoch model backup: {BACKUP_PATH}")


def parse_args():
    parser = argparse.ArgumentParser(description="Fine-tune with extra public cat photos")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from the current cat-finetuned checkpoint",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    finetune(args.epochs, args.batch_size, args.lr, resume=args.resume)
