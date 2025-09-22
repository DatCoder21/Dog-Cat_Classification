import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
import itertools
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
from data import create_dataloaders
from model import VGG


def load_checkpoint(model, optimizer, filepath, device="cpu"):
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Checkpoint file {filepath} not found")
    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    epoch = checkpoint["epoch"]
    history = checkpoint["history"]
    print(f"🔄 Loaded model from epoch {epoch+1}")
    return model, optimizer, epoch, history


def evaluate_with_preds(model, dataloader, loss_fn, device="cuda"):
    model.eval()
    test_loss, correct, total = 0.0, 0, 0
    y_true, y_pred = [], []

    with torch.inference_mode():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss = loss_fn(logits, y)
            test_loss += loss.item() * y.size(0)

            preds = logits.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

            # lưu để vẽ confusion matrix
            y_true.extend(y.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    test_loss = test_loss / max(1, total)
    test_acc = 100.0 * correct / max(1, total)
    return test_loss, test_acc, np.array(y_true), np.array(y_pred)


# confusion matrix
def plot_confusion_matrix(y_true, y_pred, classes, normalize=False, title="Confusion Matrix", cmap=plt.cm.Blues):
    cm = confusion_matrix(y_true, y_pred)

    if normalize:
        cm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
        print("Normalized confusion matrix")
    else:
        print("Confusion matrix, without normalization")

    print(cm)

    plt.figure(figsize=(6, 6))
    plt.imshow(cm, interpolation="nearest", cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, f"{cm[i, j]:.2f}" if normalize else f"{cm[i, j]}",
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.show()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    model = VGG().to(device)

    train_dir = Path(r"C:\Dat\Work\PetImages\train")
    test_dir = Path(r"C:\Dat\Work\PetImages\test")

    # Kiểm tra đường dẫn
    if not train_dir.exists() or not test_dir.exists():
        raise FileNotFoundError("Train or test directory not found")

    train_loader, test_loader, class_names = create_dataloaders(
        train_dir, test_dir, batch_size=32
    )
    print("Classes:", class_names)

    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    model, optimizer, epoch, history = load_checkpoint(
        model, optimizer, filepath=r"C:\Dat\Work\checkpoints\last.pth", device=device
    )

    test_loss, test_acc, y_true, y_pred = evaluate_with_preds(
        model, test_loader, loss_fn, device=device
    )
    print(f"Test loss: {test_loss:.4f}, Test acc: {test_acc:.2f}%")

    class_names = ["Cat", "Dog"]
    plot_confusion_matrix(y_true, y_pred, classes=class_names, normalize=False)
