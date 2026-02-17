# retrain_meta_and_calibrate.py
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  
import joblib
import numpy as np
import subprocess
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, confusion_matrix

BASE = r"D:\Pneumonia"
STACKED_X_PATH = os.path.join(BASE, "stackedX_train.npy")
Y_PATHS_TRY = [
    os.path.join(BASE, "y_train_labels.npy"),
    os.path.join(BASE, "y_train.npy"),
    os.path.join(BASE, "y_labels.npy"),
    os.path.join(BASE, "y_test_labels.npy")
]
OUT_CAL = os.path.join(BASE, "models", "meta_calibrator.joblib")

def try_load_arrays():
    if not os.path.exists(STACKED_X_PATH):
        print("Missing stackedX_train.npy. Attempting to run collect_meta_outputs.py (if present)...")
        collect_script = os.path.join(BASE, "collect_meta_outputs.py")
        if os.path.exists(collect_script):
            print("Running collect_meta_outputs.py to regenerate stacked features...")
            subprocess.run(["python", collect_script], check=True)
        else:
            raise FileNotFoundError(f"{STACKED_X_PATH} not found and collect_meta_outputs.py missing.")
    X = np.load(STACKED_X_PATH)
    # try multiple possible y filenames
    for p in Y_PATHS_TRY:
        if os.path.exists(p):
            y = np.load(p)
            y = np.asarray(y).ravel()
            print("Loaded label file:", p)
            return X, y
    raise FileNotFoundError("No suitable label file found. Expected one of: " + ", ".join(Y_PATHS_TRY))

X, y = try_load_arrays()
print("Loaded shapes:", X.shape, y.shape)
if X.shape[0] != y.shape[0]:
    # attempt to regenerate if possible
    print("Shape mismatch: X rows != y length. Attempting to run collect_meta_outputs.py to regenerate both files...")
    collect_script = os.path.join(BASE, "collect_meta_outputs.py")
    if os.path.exists(collect_script):
        subprocess.run(["python", collect_script], check=True)
        X = np.load(STACKED_X_PATH)
        for p in Y_PATHS_TRY:
            if os.path.exists(p):
                y = np.load(p).ravel()
                break
        print("After regeneration shapes:", X.shape, y.shape)
    else:
        raise ValueError(f"Mismatch after loading and cannot regenerate (collect_meta_outputs.py missing). X:{X.shape}, y:{y.shape}")

print("Label counts:", np.bincount(y))

# Use LogisticRegression inside CalibratedClassifierCV (Platt scaling). Note: use 'estimator' param.
base = LogisticRegression(max_iter=5000, class_weight='balanced', solver='lbfgs')
calibrated = CalibratedClassifierCV(estimator=base, cv=5, method='sigmoid')

# Cross-validated predicted probabilities for a sanity check
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
print("Running cross_val_predict (this may take a little while)...")
y_prob_cv = cross_val_predict(calibrated, X, y, cv=cv, method='predict_proba', n_jobs=-1)

if y_prob_cv.ndim == 2 and y_prob_cv.shape[1] == 2:
    # assume column index for pneumonia is where label==1
    y_pred_cv = (y_prob_cv[:, 1] >= 0.5).astype(int)
    acc = accuracy_score(y, y_pred_cv)
    auc = roc_auc_score(y, y_prob_cv[:, 1])
    print(f"CV Accuracy (0.5 thresh): {acc:.4f}, CV AUC: {auc:.4f}")
    print("Confusion matrix:\n", confusion_matrix(y, y_pred_cv))
    print("\nClassification report:\n", classification_report(y, y_pred_cv))
else:
    print("Unexpected shape from cross_val predict_proba:", y_prob_cv.shape)

# Fit on full data
print("\nFitting calibrated meta model on full data...")
calibrated.fit(X, y)

# save
os.makedirs(os.path.join(BASE, "models"), exist_ok=True)
joblib.dump(calibrated, OUT_CAL)
print("Saved recalibrated meta model to:", OUT_CAL)
print("Final model classes_:", calibrated.classes_)
