"""Resumable CNN resolution experiment for PneumoniaMNIST.

Runs Original, CLAHE and global HE at 28x28, 64x64 and 128x128.
Uses the resolution-specific CLAHE settings selected by run_svm.py.

Resume behaviour:
  * A (resolution, configuration, seed) is skipped only when BOTH validation
    and test metric rows exist in resolution_results.csv AND all expected
    prediction/confusion-matrix files exist.
  * If a run was interrupted part-way through, that incomplete seed is run
    again. Fully completed seeds/resolutions are left untouched.

GPU behaviour:
  * PNEUMONIA_DEVICE=auto (default): use CUDA when PyTorch detects it.
  * PNEUMONIA_DEVICE=cuda: require CUDA; stop if unavailable.
  * PNEUMONIA_DEVICE=cpu: force CPU.

Run run_svm.py first, then: python run_cnn.py
"""
import copy
import csv
import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from evaluation import (
    CSV_PATH,
    RESULTS_DIR,
    compute_metrics,
    log_result,
    save_confusion_matrix,
    save_predictions,
)
from preprocessing import get_features_ready, load_data, set_seed

SIZES = (28, 64, 128)
SEEDS = [0, 1, 2, 3, 4]
EPOCHS = 20
BATCH_SIZE = 64
LR = 1e-3
CLAHE_JSON = os.path.join(RESULTS_DIR, "best_clahe_by_size.json")


def select_device():
    requested = os.environ.get("PNEUMONIA_DEVICE", "auto").strip().lower()
    if requested not in {"auto", "cuda", "cpu"}:
        raise ValueError(
            "PNEUMONIA_DEVICE must be 'auto', 'cuda' or 'cpu'; "
            f"received {requested!r}."
        )
    cuda_ok = torch.cuda.is_available()
    if requested == "cuda" and not cuda_ok:
        raise RuntimeError(
            "PNEUMONIA_DEVICE=cuda was requested, but torch.cuda.is_available() "
            "is False. Check the NVIDIA driver and install a CUDA-enabled PyTorch build."
        )
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if cuda_ok else "cpu")


DEVICE = select_device()
PIN_MEMORY = DEVICE.type == "cuda"


def print_device_info():
    print("\n========== COMPUTE DEVICE ==========")
    print(f"PyTorch version : {torch.__version__}")
    print(f"PyTorch CUDA    : {torch.version.cuda}")
    print(f"CUDA available  : {torch.cuda.is_available()}")
    print(f"Selected device : {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"GPU             : {torch.cuda.get_device_name(DEVICE)}")
        props = torch.cuda.get_device_properties(DEVICE)
        print(f"GPU memory      : {props.total_memory / (1024 ** 3):.2f} GB")
        torch.backends.cudnn.benchmark = True
    else:
        print("GPU acceleration is NOT active; CNN will run on the CPU.")
    print("====================================\n")


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((7, 7)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def make_loaders(prepared, y_train, y_val, y_test):
    """Build DataLoaders from cached tensors; preprocessing is not repeated per seed."""
    train_ds = TensorDataset(
        prepared["train"], torch.as_tensor(y_train, dtype=torch.long)
    )
    val_ds = TensorDataset(
        prepared["val"], torch.as_tensor(y_val, dtype=torch.long)
    )
    test_ds = TensorDataset(
        prepared["test"], torch.as_tensor(y_test, dtype=torch.long)
    )
    common = {
        "batch_size": BATCH_SIZE,
        "num_workers": 0,
        "pin_memory": PIN_MEMORY,
    }
    return (
        DataLoader(train_ds, shuffle=True, **common),
        DataLoader(val_ds, shuffle=False, **common),
        DataLoader(test_ds, shuffle=False, **common),
    )


@torch.no_grad()
def predict(model, loader):
    model.eval()
    predictions = []
    for xb, _ in loader:
        xb = xb.to(DEVICE, non_blocking=PIN_MEMORY)
        logits = model(xb)
        predictions.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(predictions)


def clahe_params(size):
    if not os.path.exists(CLAHE_JSON):
        raise FileNotFoundError(
            f"{CLAHE_JSON} not found. Run run_svm.py first so CLAHE settings "
            "are selected on the validation set and shared with the CNN."
        )
    with open(CLAHE_JSON, "r", encoding="utf-8") as f:
        all_params = json.load(f)
    key = str(size)
    if key not in all_params:
        raise KeyError(
            f"No CLAHE parameters for resolution {size}. Run run_svm.py first."
        )
    selected = all_params[key]
    return {
        "clip_limit": float(selected["clip_limit"]),
        "tile_grid": tuple(selected["tile_grid"]),
    }


def prepare_config_tensors(method, params, splits):
    """Apply preprocessing once per split/configuration and cache tensors on CPU."""
    prepared = {}
    for split_name in ("train", "val", "test"):
        images, _ = splits[split_name]
        arr = get_features_ready(images, method, **params)
        prepared[split_name] = torch.from_numpy(arr).to(
            dtype=torch.float32
        ).unsqueeze(1)
    return prepared


def prediction_paths(method, size, seed):
    pred_dir = os.path.join(RESULTS_DIR, "predictions")
    cm_dir = os.path.join(RESULTS_DIR, "confusion")
    return (
        os.path.join(
            pred_dir, f"cnn_{method}_{size}x{size}_val_seed{seed}.npz"
        ),
        os.path.join(
            pred_dir, f"cnn_{method}_{size}x{size}_test_seed{seed}.npz"
        ),
        os.path.join(
            cm_dir, f"cnn_{size}_{method}_seed{seed}_test.png"
        ),
    )


def find_completed_runs():
    """Return completed (resolution, config, seed) keys from the results CSV.

    A result is considered complete only if both split rows and all three
    output artifacts exist. This prevents a crash between CSV logging and
    writing prediction files from causing an incomplete run to be skipped.
    """
    split_rows = {}
    if not os.path.exists(CSV_PATH) or os.path.getsize(CSV_PATH) == 0:
        return set()

    with open(CSV_PATH, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"resolution", "model", "config", "seed", "split"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise RuntimeError(
                f"{CSV_PATH} does not contain the required columns {sorted(required)}. "
                "Use the resolution-extension evaluation.py with this script."
            )
        for row in reader:
            if row.get("model", "").strip().lower() != "cnn":
                continue
            try:
                key = (
                    int(row["resolution"]),
                    row["config"].strip().lower(),
                    int(row["seed"]),
                )
            except (TypeError, ValueError, KeyError):
                continue
            split_rows.setdefault(key, set()).add(row.get("split", "").strip().lower())

    completed = set()
    for key, splits_found in split_rows.items():
        size, method, seed = key
        if not {"val", "test"}.issubset(splits_found):
            continue
        val_path, test_path, cm_path = prediction_paths(method, size, seed)
        if all(os.path.isfile(path) for path in (val_path, test_path, cm_path)):
            completed.add(key)
    return completed


def train_one(prepared, ytr, yva, yte, seed):
    set_seed(seed)
    tr_loader, va_loader, te_loader = make_loaders(prepared, ytr, yva, yte)

    counts = np.bincount(ytr, minlength=2)
    if np.any(counts == 0):
        raise ValueError(f"Both classes must be present in train; found {counts}.")
    weights = torch.tensor(
        len(ytr) / (2.0 * counts), dtype=torch.float32, device=DEVICE
    )
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    model = SmallCNN().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_f1 = -1.0
    best_state = None
    best_epoch = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in tr_loader:
            xb = xb.to(DEVICE, non_blocking=PIN_MEMORY)
            yb = yb.to(DEVICE, non_blocking=PIN_MEMORY)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()

        val_pred = predict(model, va_loader)
        val_metrics = compute_metrics(yva, val_pred)
        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch

    if best_state is None:
        raise RuntimeError("Training finished without producing a model checkpoint.")

    model.load_state_dict(best_state)
    val_pred = predict(model, va_loader)
    test_pred = predict(model, te_loader)
    val_metrics = compute_metrics(yva, val_pred)
    test_metrics = compute_metrics(yte, test_pred)
    return val_metrics, test_metrics, val_pred, test_pred, best_epoch


def main():
    print_device_info()
    completed = find_completed_runs()
    total_runs = len(SIZES) * 3 * len(SEEDS)
    print(
        f"Resume check: {len(completed)}/{total_runs} CNN runs already complete; "
        f"{total_runs - len(completed)} remaining."
    )
    if completed:
        for size in SIZES:
            done_for_size = sum(1 for key in completed if key[0] == size)
            print(f"  {size}x{size}: {done_for_size}/15 completed runs will be skipped")

    reference_labels = {}

    for size in SIZES:
        pending_for_size = [
            (method, seed)
            for method in ("original", "clahe", "he")
            for seed in SEEDS
            if (size, method, seed) not in completed
        ]
        if not pending_for_size:
            print(f"\n========== SKIPPING {size}x{size}: all CNN runs already complete ==========")
            continue

        print(f"\n================ CNN: {size}x{size} on {DEVICE} ================")
        print(
            f"Pending at this resolution: {len(pending_for_size)}/15 runs "
            f"(completed runs will not be repeated)."
        )
        splits = load_data(size=size)
        ytr = splits["train"][1]
        yva = splits["val"][1]
        yte = splits["test"][1]

        for split_name, (_, labels) in splits.items():
            if split_name in reference_labels:
                if not np.array_equal(reference_labels[split_name], labels):
                    raise RuntimeError(
                        f"Label order differs for split={split_name} at size={size}."
                    )
            else:
                reference_labels[split_name] = labels.copy()

        configs = {
            "original": {},
            "clahe": clahe_params(size),
            "he": {},
        }

        for method, params in configs.items():
            seeds_to_run = [
                seed for seed in SEEDS
                if (size, method, seed) not in completed
            ]
            if not seeds_to_run:
                print(f"\n[SKIP] {size}x{size} / {method}: all seeds already complete")
                continue

            print(
                f"\nPreparing {method} data for {size}x{size} once... "
                f"Seeds to run: {seeds_to_run}"
            )
            prepared = prepare_config_tensors(method, params, splits)

            for seed in seeds_to_run:
                key = (size, method, seed)
                print(f"\n[RUN] resolution={size}, config={method}, seed={seed}")
                val_m, test_m, val_pred, test_pred, best_epoch = train_one(
                    prepared, ytr, yva, yte, seed
                )
                params_text = (
                    f"preprocess={params}; best_epoch={best_epoch}; "
                    "adaptive_pool=7x7"
                )

                # Save artifacts first. The run will be considered complete only
                # after both CSV rows and all files exist on the next launch.
                save_confusion_matrix(
                    yte, test_pred,
                    f"CNN {size}x{size} - {method} seed {seed} (test)",
                    f"cnn_{size}_{method}_seed{seed}_test.png",
                )
                save_predictions("cnn", method, size, seed, "val", yva, val_pred)
                save_predictions("cnn", method, size, seed, "test", yte, test_pred)
                log_result(
                    "cnn", method, params_text, seed, "val", val_m,
                    resolution=size,
                )
                log_result(
                    "cnn", method, params_text, seed, "test", test_m,
                    resolution=size,
                )

                completed.add(key)
                print(
                    f"[DONE] [{size}][{method}] seed={seed} epoch={best_epoch} "
                    f"val F1={val_m['f1']:.3f} | TEST recall={test_m['recall']:.3f} "
                    f"fn={test_m['fn']} F1={test_m['f1']:.3f} "
                    f"acc={test_m['accuracy']:.3f} device={DEVICE}"
                )
            del prepared

    print("\nCNN resolution experiment finished.")
    print(f"Completed runs recognised: {len(completed)}/{total_runs}")
    print("Run `python summarize.py` to refresh the summary table.")


if __name__ == "__main__":
    main()
