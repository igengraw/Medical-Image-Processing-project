"""Explore PneumoniaMNIST at 28x28, 64x64 and 128x128.

Run: python explore.py
Outputs: printed split/class statistics and figures/size_<resolution>/.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from preprocessing import load_data, preprocess, set_seed

SIZES = (28, 64, 128)
CLASS_NAMES = {0: "Normal", 1: "Pneumonia"}


def print_statistics(splits, size):
    print(f"\n================ {size}x{size} ================")
    print("\n=== Images per class in each split ===")
    print(f"{'split':<8}{'total':>8}{'normal':>9}{'pneumonia':>12}{'% pneumonia':>14}")
    for name, (X, y) in splits.items():
        n0 = int((y == 0).sum())
        n1 = int((y == 1).sum())
        pct = 100.0 * n1 / len(y) if len(y) else 0.0
        print(f"{name:<8}{len(y):>8}{n0:>9}{n1:>12}{pct:>13.1f}%")

    X, y = splits["train"]
    print("\n=== Format ===")
    print(f"shape of one image: {X.shape[1:]}, dtype: {X.dtype}, min: {X.min()}, max: {X.max()}")
    print("\n=== Mean pixel intensity (train) ===")
    for c, label in CLASS_NAMES.items():
        values = X[y == c]
        print(f"{label:<10} mean={values.mean():.1f}  std={values.std():.1f}")


def plot_class_distribution(splits, fig_dir):
    fig, ax = plt.subplots(figsize=(6, 4))
    width = 0.35
    xs = np.arange(len(splits))
    for i, (c, label) in enumerate(CLASS_NAMES.items()):
        counts = [int((y == c).sum()) for _, (_, y) in splits.items()]
        ax.bar(xs + (i - 0.5) * width, counts, width, label=label)
    ax.set_xticks(xs)
    ax.set_xticklabels(list(splits.keys()))
    ax.set_ylabel("number of images")
    ax.set_title("Class distribution per split")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "class_distribution.png"), dpi=150)
    plt.close(fig)


def plot_examples(X, y, fig_dir, n=8):
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, n, figsize=(1.6 * n, 3.6))
    for row, (c, label) in enumerate(CLASS_NAMES.items()):
        class_indices = np.where(y == c)[0]
        selected = rng.choice(class_indices, n, replace=False)
        for col, idx in enumerate(selected):
            axes[row, col].imshow(X[idx], cmap="gray", vmin=0, vmax=255)
            axes[row, col].axis("off")
        axes[row, 0].set_title(label, loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "examples.png"), dpi=150)
    plt.close(fig)


def plot_intensity_histograms(X, y, fig_dir):
    fig, ax = plt.subplots(figsize=(6, 4))
    for c, label in CLASS_NAMES.items():
        ax.hist(
            X[y == c].ravel(), bins=64, range=(0, 255),
            alpha=0.5, density=True, label=label,
        )
    ax.set_xlabel("pixel intensity")
    ax.set_ylabel("density")
    ax.set_title("Intensity histogram per class (train)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "intensity_histograms.png"), dpi=150)
    plt.close(fig)


def plot_preprocessing_comparison(X, y, fig_dir, n=4):
    """Rows: original / CLAHE / global HE; image rows followed by histograms."""
    rng = np.random.default_rng(1)
    selected = np.concatenate([
        rng.choice(np.where(y == c)[0], n // 2, replace=False)
        for c in CLASS_NAMES
    ])
    sample = X[selected]
    versions = {
        "Original": preprocess(sample, "original"),
        "CLAHE (clip=2, 4x4)": preprocess(
            sample, "clahe", clip_limit=2.0, tile_grid=(4, 4)
        ),
        "Global HE": preprocess(sample, "he"),
    }

    fig, axes = plt.subplots(
        2 * len(versions), n,
        figsize=(2 * n, 2 * 2 * len(versions)),
        squeeze=False,
    )
    for row, (title, imgs) in enumerate(versions.items()):
        for col in range(n):
            ax_img = axes[2 * row, col]
            ax_img.imshow(imgs[col], cmap="gray", vmin=0, vmax=255)
            ax_img.axis("off")
            if col == 0:
                ax_img.set_title(title, loc="left", fontsize=9)
            ax_hist = axes[2 * row + 1, col]
            ax_hist.hist(imgs[col].ravel(), bins=32, range=(0, 255))
            ax_hist.set_yticks([])
            ax_hist.tick_params(labelsize=7)
    fig.suptitle("Original vs CLAHE vs global HE (images + histograms)")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "preprocessing_comparison.png"), dpi=150)
    plt.close(fig)


def main():
    set_seed()
    for size in SIZES:
        fig_dir = os.path.join("figures", f"size_{size}")
        os.makedirs(fig_dir, exist_ok=True)
        splits = load_data(size=size)
        print_statistics(splits, size)
        X_train, y_train = splits["train"]
        plot_class_distribution(splits, fig_dir)
        plot_examples(X_train, y_train, fig_dir)
        plot_intensity_histograms(X_train, y_train, fig_dir)
        plot_preprocessing_comparison(X_train, y_train, fig_dir)
        print(f"Figures saved to ./{fig_dir}/")


if __name__ == "__main__":
    main()
