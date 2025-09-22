import matplotlib.pyplot as plt
import random
from PIL import Image

def plot_transformed_images(image_paths, transform, n=3, seed=42):
    random.seed(seed)
    random_image_paths = random.sample(image_paths, k=n)
    for image_path in random_image_paths:
        with Image.open(image_path) as f:
            fig, ax = plt.subplots(1, 2)
            ax[0].imshow(f) 
            ax[0].set_title(f"Original \nSize: {f.size}")
            ax[0].axis("off")

            transformed_image = transform(f).permute(1, 2, 0) 
            ax[1].imshow(transformed_image) 
            ax[1].set_title(f"Transformed \nSize: {transformed_image.shape}")
            ax[1].axis("off")

            fig.suptitle(f"Class: {image_path.parent.stem}", fontsize=16)

def plot_loss_curves(history, show=True, save_dir=None):
    import matplotlib.pyplot as plt
    epochs = history["epoch"]

    # loss
    plt.figure()
    plt.plot(epochs, history["train_loss"], label="train_loss")
    if len(history["val_loss"]) > 0:
        plt.plot(epochs, history["val_loss"], label="val_loss")
    plt.legend(); plt.xlabel("epoch"); plt.ylabel("loss"); plt.title("Loss")
    if save_dir: plt.savefig(f"{save_dir}/loss.png", bbox_inches="tight")
    if show: plt.show()
    plt.close()

    # acc
    plt.figure()
    plt.plot(epochs, history["train_acc"], label="train_acc")
    if len(history["val_acc"]) > 0:
        plt.plot(epochs, history["val_acc"], label="val_acc")
    plt.legend(); plt.xlabel("epoch"); plt.ylabel("accuracy"); plt.title("Accuracy")
    if save_dir: plt.savefig(f"{save_dir}/acc.png", bbox_inches="tight")
    if show: plt.show()
    plt.close()
