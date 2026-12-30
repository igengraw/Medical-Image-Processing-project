PneumoniaMNIST resolution extension
===================================

Files
-----
preprocessing.py  Shared data loading and image preprocessing (28/64/128/224).
evaluation.py     Shared metrics, CSV logging, confusion matrices and saved predictions.
explore.py        Dataset exploration and figures for 28, 64 and 128.
run_svm.py        HOG+SVM experiments for all three resolutions.
run_cnn.py        CNN experiments for all three resolutions.
summarize.py      Test-results table grouped by resolution/model/configuration.

Recommended order
-----------------
1. Install/update the packages in the project's existing virtual environment:
   python -m pip install -U medmnist scikit-image scikit-learn opencv-python matplotlib pandas
   Install a PyTorch build compatible with the computer and Python version separately.

2. Run dataset exploration:
   python explore.py

3. Run HOG+SVM first. It selects CLAHE parameters on validation and writes
   results/best_clahe_by_size.json, which is then reused by the CNN:
   python run_svm.py

4. Run CNN:
   python run_cnn.py

5. Build the comparison table:
   python summarize.py

Outputs
-------
results/resolution_results.csv       One row per model/config/size/seed/split.
results/resolution_summary.csv       Test mean/std grouped by resolution.
results/best_clahe_by_size.json      Validation-selected CLAHE parameters per size.
results/confusion/                   Confusion matrices.
results/predictions/                 Per-image val/test predictions for later analysis.
figures/size_28/, size_64/, size_128/ Dataset exploration plots.

Important methodological notes
------------------------------
- The new scripts use resolution_results.csv rather than the old results.csv,
  so they do not mix incompatible CSV schemas or overwrite the Week 2 results.
- The 28x28 baseline is rerun with the same new pipeline. Compare it with the
  earlier Week 2 numbers as a reproducibility check, but use the new CSV for
  the resolution comparison.
- HOG uses 7 cells per side at each resolution (cell sizes 4, 9 and 18 pixels).
  This keeps the descriptor size comparable instead of increasing HOG feature
  dimensionality as image resolution grows.
- The CNN uses AdaptiveAvgPool2d((7, 7)) before its existing classifier head.
  This supports all input sizes without changing the classifier's parameter count.
- run_svm.py must be run before run_cnn.py so both classifiers use the same
  CLAHE parameters selected on validation for each resolution.
- Test data is not used for hyperparameter selection. Predictions are saved
  for both validation and test splits to support the next error-analysis stage.
