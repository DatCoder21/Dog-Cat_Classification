import os
import math
import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR
import matplotlib.pyplot as plt
from tqdm import tqdm
from pathlib import Path

from data import create_dataloaders
from model import VGG
from evaluate import test_step
from utils import plot_loss_curves

# -----------------------------
# Scheduler: Warmup + Cosine
# -----------------------------
def _warmup_cosine(optimizer, epochs, warmup=3, base_lr=5e-4, min_lr=1e-6):
    """Learning rate scheduler với warmup và cosine annealing."""
    minf = max(min_lr / max(base_lr, 1e-12), 1e-4)
    
    def lr_lambda(epoch):
        if epoch < warmup:
            return (epoch + 1) / max(1, warmup)
        t = (epoch - warmup) / max(1, epochs - warmup)
        return minf + (1 - minf) * 0.5 * (1 + math.cos(math.pi * t))
    
    return LambdaLR(optimizer, lr_lambda=lr_lambda)

# -----------------------------
# Forward helper: hỗ trợ input 5D
# -----------------------------
def _forward_avg(model, x):
    """
    4D: (B,C,H,W) -> (B,cls)
    5D: (B,S,C,H,W) -> mean over S -> (B,cls)
    """
    if x.ndim == 5:
        B, S, C, H, W = x.shape
        x_flat = x.view(B * S, C, H, W)
        outputs = model(x_flat)
        return outputs.view(B, S, -1).mean(1)
    elif x.ndim == 4:
        return model(x)
    else:
        raise ValueError(f"Expected 4D/5D tensor, got {tuple(x.shape)}")

# -----------------------------
# Plot training curves
# -----------------------------
def _plot_training_curves(history, show=True, save_dir=None):
    """Vẽ 2 biểu đồ riêng: Loss và Accuracy."""
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
    
    epochs = history["epoch"]

    # Loss
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history["train_loss"], label="train_loss")
    if len(history["val_loss"]) > 0:
        plt.plot(epochs, history["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training/Validation Loss")
    plt.legend()
    plt.grid(True)
    
    if save_dir:
        plt.savefig(os.path.join(save_dir, "loss.png"), bbox_inches="tight")
    if show:
        plt.show()
    plt.close()

    # Accuracy
    if len(history["train_acc"]) > 0:
        plt.figure(figsize=(10, 6))
        plt.plot(epochs, history["train_acc"], label="train_acc")
        if len(history["val_acc"]) > 0:
            plt.plot(epochs, history["val_acc"], label="val_acc")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy (%)")
        plt.title("Training/Validation Accuracy")
        plt.legend()
        plt.grid(True)
        
        if save_dir:
            plt.savefig(os.path.join(save_dir, "acc.png"), bbox_inches="tight")
        if show:
            plt.show()
        plt.close()
        
# -----------------------------
# Checkpoint
# -----------------------------
def save_checkpoint(model, optimizer, epoch, history, filepath="checkpoints/last.pth"):
    """Lưu checkpoint của model."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": history
    }
    torch.save(checkpoint, filepath)
    print(f"✅ Saved checkpoint at epoch {epoch+1} to {filepath}")
    
# -----------------------------
# Load model
# ----------------------------- 
def load_checkpoint(model, optimizer, filepath="checkpoints/last.pth", device="cpu"):
    """Tải checkpoint của model."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Checkpoint file {filepath} not found")
    
    checkpoint = torch.load(filepath, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    epoch = checkpoint["epoch"]
    history = checkpoint["history"]
    print(f"🔄 Resumed from epoch {epoch+1}")
    return model, optimizer, epoch, history

# -----------------------------
# Training loop
# -----------------------------
def train_model(model, train_loader, val_loader=None,
                num_epochs=30, lr=5e-4, weight_decay=1e-4,
                label_smoothing=0.05, device='cuda',
                warmup_epochs=3, min_lr=1e-6,
                patience=10, min_delta=1e-5, max_grad_norm=1.0,
                plot=True, save_plots_dir=None, return_history=False,
                checkpoint_dir="checkpoints", resume=False):

    # Tạo thư mục checkpoint
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, "last.pth")
    
    model = model.to(device)
    crit = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sch = _warmup_cosine(opt, num_epochs, warmup_epochs, lr, min_lr)

    # Khởi tạo history
    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "lr": []
    }

    # Resume từ checkpoint nếu có
    start_epoch = 0
    if resume and os.path.exists(checkpoint_path):
        model, opt, start_epoch, history = load_checkpoint(model, opt, checkpoint_path, device)
        # Điều chỉnh scheduler để tiếp tục từ epoch đúng
        for _ in range(start_epoch):
            sch.step()

    best_loss = float('inf')
    best_epoch = -1
    bad_epochs = 0
    best_state = None

    for epoch in range(start_epoch, num_epochs):
        # ---- train ----
        model.train()
        running_loss = 0.0
        running_correct = 0
        total_samples = 0
        
        train_loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for x, y in train_loop:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)

            # Xử lý multi-crop ở train
            if x.ndim == 5:
                B, S, C, H, W = x.shape
                x = x.view(B * S, C, H, W)
                y = y.repeat_interleave(S)

            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            
            if max_grad_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                
            opt.step()

            # Tính metrics
            batch_size = y.size(0)
            running_loss += loss.item() * batch_size
            running_correct += (logits.argmax(1) == y).sum().item()
            total_samples += batch_size
            
            # Cập nhật progress bar
            train_loop.set_postfix({
                'loss': f"{running_loss/total_samples:.4f}",
                'acc': f"{100.0*running_correct/total_samples:.2f}%"
            })

        train_loss = running_loss / total_samples
        train_acc = 100.0 * running_correct / total_samples

        # Cập nhật learning rate
        cur_lr = opt.param_groups[0]["lr"]
        sch.step()

        print(f"Train Loss: {train_loss:.4f} | Acc: {train_acc:.2f}% | LR: {cur_lr:.6f}")

        # ---- Validation ----
        val_loss = None
        val_acc = None
        
        if val_loader is not None:
            model.eval()
            val_running_loss = 0.0
            val_running_correct = 0
            val_total_samples = 0
            
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                    logits = _forward_avg(model, x)  # avg theo S ở VAL
                    
                    batch_size = y.size(0)
                    val_running_loss += crit(logits, y).item() * batch_size
                    val_running_correct += (logits.argmax(1) == y).sum().item()
                    val_total_samples += batch_size

            val_loss = val_running_loss / val_total_samples
            val_acc = 100.0 * val_running_correct / val_total_samples
            print(f"Val Loss: {val_loss:.4f} | Acc: {val_acc:.2f}%\n")

            # Lưu checkpoint
            save_checkpoint(model, opt, epoch, history, filepath=checkpoint_path)

            # ---- early stopping ----
            if val_loss < best_loss - min_delta:
                best_loss = val_loss
                best_epoch = epoch + 1
                bad_epochs = 0
                best_state = copy.deepcopy(model.state_dict())
                # Lưu model tốt nhất
                best_model_path = os.path.join(checkpoint_dir, "best_model.pth")
                torch.save(model.state_dict(), best_model_path)
            else:
                bad_epochs += 1
                if bad_epochs >= patience:
                    print(f"Early stopping triggered at epoch {epoch+1}. Best val loss: {best_loss:.4f} at epoch {best_epoch}")
                    break

        # Lưu lịch sử training
        history["epoch"].append(epoch + 1)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["lr"].append(cur_lr)
        
        if val_loader is not None:
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
        else:
            history["val_loss"].append(None)
            history["val_acc"].append(None)

    # Kết thúc training
    if best_state is not None:
        print(f'Best model at epoch {best_epoch} with val loss: {best_loss:.4f}')
        model.load_state_dict(best_state)
    else:
        print('Training completed without validation')

    # Vẽ biểu đồ
    if plot:
        _plot_training_curves(history, show=False, save_dir=save_plots_dir)

    return (model, history) if return_history else model


if __name__ == "__main__":
    # Thiết lập device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Khởi tạo model
    model = VGG().to(device)

    # Paths
    train_dir = Path(r"C:\Dat\Work\PetImages\train")
    test_dir = Path(r"C:\Dat\Work\PetImages\test")

    # Kiểm tra đường dẫn
    if not train_dir.exists() or not test_dir.exists():
        raise FileNotFoundError("Train or test directory not found")

    # Tạo DataLoader
    train_loader, test_loader, class_names = create_dataloaders(
        train_dir, test_dir, batch_size=32
    )
    print("Classes:", class_names)

    # Huấn luyện model
    model, hist = train_model(
        model, 
        train_loader, 
        test_loader,
        num_epochs=30, 
        plot=True, 
        return_history=True,
        save_plots_dir="plots",
        checkpoint_dir="checkpoints",
        resume=True  # Có thể tiếp tục từ checkpoint trước đó
    )

    # Lưu model
    os.makedirs("saved_models", exist_ok=True)
    model_save_path = "saved_models/vgg_petimages.pth"
    torch.save(model.state_dict(), model_save_path)
    print(f"✅ Model saved to {model_save_path}")