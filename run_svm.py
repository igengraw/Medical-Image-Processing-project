"""HOG + SVM resolution experiment for PneumoniaMNIST.

Runs Original, CLAHE and global HE at 28x28, 64x64 and 128x128.
CLAHE parameters and C are selected using VALIDATION data only.
The same resolution-specific CLAHE parameters are saved for run_cnn.py.

Run: python run_svm.py
"""
import itertools
import json
import os

import numpy as np
from skimage.feature import hog
from sklearn.svm import SVC

from evaluation import (
    RESULTS_DIR,
    compute_metrics,
    log_result,
    save_confusion_matrix,
    save_predictions,
)
from preprocessing import (
    CLAHE_CLIP_LIMITS,
    CLAHE_TILE_GRIDS,
    SEED,
    get_features_ready,
    load_data,
    set_seed,
)

SIZES = (28, 64, 128)
SELECT_BY = "f1"  # Keep the same selection rule for every configuration.
C_GRID = [0.1, 1, 10, 100]
CLAHE_JSON = os.path.join(RESULTS_DIR, "best_clahe_by_size.json")


def hog_params_for_size(size):
    """Keep 7 HOG cells per side at every resolution.

    This keeps the HOG descriptor dimensionality comparable across sizes.
    28 -> 4px/cell, 64 -> 9px/cell, 128 -> 18px/cell.
    """
    cell = max(1, int(size) // 7)
    return dict(
        orientations=9,
        pixels_per_cell=(cell, cell),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    )


def extract_hog(images: np.ndarray, size: int) -> np.ndarray:
    params = hog_params_for_size(size)
    return np.asarray([hog(img, **params) for img in images], dtype=np.float32)


def best_svm(Ftr, ytr, Fva, yva):
    """Try the C grid and return (best_C, validation_metrics, fitted_model)."""
    best = None
    for C in C_GRID:
        clf = SVC(
            C=C,
            kernel="rbf",
            gamma="scale",
            class_weight="balanced",
            random_state=SEED,
        )
        clf.fit(Ftr, ytr)
        metrics = compute_metrics(yva, clf.predict(Fva))
        if best is None or metrics[SELECT_BY] > best[1][SELECT_BY]:
            best = (C, metrics, clf)
    return best


def candidates(method):
    """Generate preprocessing parameter candidates for one configuration."""
    if method == "clahe":
        for clip, tile in itertools.product(CLAHE_CLIP_LIMITS, CLAHE_TILE_GRIDS):
            yield {"clip_limit": clip, "tile_grid": tile}
    else:
        yield {}


def update_clahe_json(size, params):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    if os.path.exists(CLAHE_JSON):
        with open(CLAHE_JSON, "r", encoding="utf-8") as f:
            all_params = json.load(f)
    else:
        all_params = {}
    all_params[str(size)] = {
        "clip_limit": float(params["clip_limit"]),
        "tile_grid": list(params["tile_grid"]),
    }
    with open(CLAHE_JSON, "w", encoding="utf-8") as f:
        json.dump(all_params, f, indent=2)


def main():
    set_seed()
    reference_labels = {}

    for size in SIZES:
        print(f"\n================ SVM: {size}x{size} ================")
        splits = load_data(size=size)
        (Xtr, ytr), (Xva, yva), (Xte, yte) = (
            splits["train"], splits["val"], splits["test"]
        )

        # MedMNIST+ provides the same official split sizes. Check label order
        # before treating predictions at different resolutions as paired cases.
        for split_name, (_, labels) in splits.items():
            if split_name in reference_labels:
                if not np.array_equal(reference_labels[split_name], labels):
                    raise RuntimeError(
                        f"Label order differs for split={split_name} at size={size}. "
                        "Do not compare per-image errors across resolutions."
                    )
            else:
                reference_labels[split_name] = labels.copy()

        current_hog_params = hog_params_for_size(size)
        print(f"HOG parameters: {current_hog_params}")

        for method in ("original", "clahe", "he"):
            chosen = None  # (preprocessing_params, C, validation_metrics, model)
            for prep_params in candidates(method):
                Xtr_ready = get_features_ready(Xtr, method, **prep_params)
                Xva_ready = get_features_ready(Xva, method, **prep_params)
                Ftr = extract_hog(Xtr_ready, size)
                Fva = extract_hog(Xva_ready, size)
                C, val_metrics, clf = best_svm(Ftr, ytr, Fva, yva)

                print(
                    f"[{size}][{method}] {prep_params} C={C} "
                    f"val {SELECT_BY}={val_metrics[SELECT_BY]:.3f} "
                    f"recall={val_metrics['recall']:.3f} fn={val_metrics['fn']}"
                )
                if chosen is None or val_metrics[SELECT_BY] > chosen[2][SELECT_BY]:
                    chosen = (prep_params, C, val_metrics, clf)

            prep_params, C, val_metrics, clf = chosen
            params_text = (
                f"preprocess={prep_params}; C={C}; "
                f"hog={current_hog_params}; selected_by={SELECT_BY}"
            )
            log_result(
                "svm", method, params_text, SEED, "val", val_metrics,
                resolution=size,
            )

            # Rebuild validation features with the SELECTED preprocessing parameters.
            # Do not reuse Fva from the final grid-search iteration: the best
            # CLAHE candidate may have been an earlier combination.
            Xva_selected = get_features_ready(Xva, method, **prep_params)
            Fva_selected = extract_hog(Xva_selected, size)
            val_pred = clf.predict(Fva_selected)

            # Test data is not involved in any parameter selection.
            Xte_ready = get_features_ready(Xte, method, **prep_params)
            Fte = extract_hog(Xte_ready, size)
            test_pred = clf.predict(Fte)
            test_metrics = compute_metrics(yte, test_pred)
            log_result(
                "svm", method, params_text, SEED, "test", test_metrics,
                resolution=size,
            )

            save_confusion_matrix(
                yva, val_pred, f"SVM {size}x{size} - {method} (validation)",
                f"svm_{size}_{method}_val.png",
            )
            save_confusion_matrix(
                yte, test_pred, f"SVM {size}x{size} - {method} (test)",
                f"svm_{size}_{method}_test.png",
            )
            save_predictions("svm", method, size, SEED, "val", yva, val_pred)
            save_predictions("svm", method, size, SEED, "test", yte, test_pred)

            print(
                f"==> {size} [{method}]: TEST recall={test_metrics['recall']:.3f} "
                f"fn={test_metrics['fn']} f1={test_metrics['f1']:.3f} "
                f"acc={test_metrics['accuracy']:.3f}\n"
            )

            if method == "clahe":
                update_clahe_json(size, prep_params)

    print(f"Saved resolution-specific CLAHE settings to {CLAHE_JSON}")


if __name__ == "__main__":
    main()
