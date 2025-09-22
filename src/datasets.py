import os
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


image_path = Path(r"C:\Dat\Work\PetImages")

train_dir = image_path / "train"
test_dir = image_path / "test"

if not train_dir.exists() or not test_dir.exists():
    print("Splitting dataset into train/test...")

    classes = [d.name for d in image_path.iterdir() if d.is_dir() and d.name not in ["train", "test"]]

    for cls in classes:
        cls_path = image_path / cls
        images = list(cls_path.glob("*.jpg"))  

        train_imgs, test_imgs = train_test_split(images, test_size=0.2, random_state=42)

        (train_dir / cls).mkdir(parents=True, exist_ok=True)
        (test_dir / cls).mkdir(parents=True, exist_ok=True)

        for img in train_imgs:
            shutil.copy(img, train_dir / cls / img.name)
        for img in test_imgs:
            shutil.copy(img, test_dir / cls / img.name)

    print("Dataset successfully split into train/test.")
else:
    print("Train/Test folders already exist, skipping split.")

print(f"Train dir: {train_dir}")
print(f"Test dir: {test_dir}")

