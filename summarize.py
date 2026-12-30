"""Print test metrics grouped by resolution, model and preprocessing config.

Run: python summarize.py
"""
import os
import pandas as pd

CSV_PATH = os.path.join("results", "resolution_results.csv")
SUMMARY_PATH = os.path.join("results", "resolution_summary.csv")


def main():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(
            f"{CSV_PATH} not found. Run run_svm.py and run_cnn.py first."
        )

    df = pd.read_csv(CSV_PATH)
    required = {"resolution", "model", "config", "seed", "split"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            f"The results file is missing columns {sorted(missing)}. "
            "Check that you are using the resolution-extension scripts."
        )

    # Remove repeated script runs, retaining the latest row for each experiment.
    key = ["resolution", "model", "config", "seed", "split"]
    before = len(df)
    df = df.drop_duplicates(subset=key, keep="last")
    if len(df) < before:
        print(
            f"WARNING: removed {before - len(df)} duplicate rows "
            "(one or more experiment scripts were run again)."
        )

    test = df[df["split"] == "test"].copy()
    if test.empty:
        raise ValueError("No test rows were found in the results CSV.")

    metrics = ["accuracy", "precision", "recall", "f1", "fn"]
    summary = test.groupby(["resolution", "model", "config"])[metrics].agg(["mean", "std"]).round(3)
    run_counts = test.groupby(["resolution", "model", "config"])["seed"].nunique()
    summary.insert(0, ("runs", "count"), run_counts)

    print("\nTest results (mean and std; SVM has one run, so std is NaN):\n")
    print(summary.to_string())

    os.makedirs("results", exist_ok=True)
    summary.to_csv(SUMMARY_PATH)
    print(f"\nSaved to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
