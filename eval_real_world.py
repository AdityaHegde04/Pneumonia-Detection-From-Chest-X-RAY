# eval_real_world.py
# Place real-world images in D:\Pneumonia\real_world\NORMAL and ...\PNEUMONIA (optional labels).
# Usage: python D:\Pneumonia\eval_real_world.py

import os, json, numpy as np
from collections import defaultdict
from predict_pneumonia_fixed import predict_image

REAL_DIR = r"D:\Pneumonia\real_world"   
N_BINS = 15

def compute_ece(probs, labels, n_bins=N_BINS):
    probs = np.array(probs)
    labels = np.array(labels)
    bins = np.linspace(0,1,n_bins+1)
    ece = 0.0
    for i in range(n_bins):
        lo,hi = bins[i],bins[i+1]
        mask = (probs>lo)&(probs<=hi)
        if mask.sum()==0: continue
        acc = labels[mask].mean()
        conf = probs[mask].mean()
        ece += (mask.sum()/probs.shape[0]) * abs(acc-conf)
    return ece

# gather files (if you don't have labels, put them in real_world/unlabeled and script will still report stats)
files = []
labels = []
for entry in sorted(os.listdir(REAL_DIR)):
    path = os.path.join(REAL_DIR, entry)
    if not os.path.isdir(path):
        continue
    if entry.lower() == "unlabeled":
        continue
    lbl_val = 0 if "normal" in entry.lower() else 1
    for f in sorted(os.listdir(path)):
        if f.lower().endswith((".png",".jpg",".jpeg",".bmp")):
            files.append(os.path.join(path, f))
            labels.append(lbl_val)

# also allow unlabeled folder (keeps label = -1)
unlabeled = os.path.join(REAL_DIR, "unlabeled")
if os.path.isdir(unlabeled):
    for f in sorted(os.listdir(unlabeled)):
        if f.lower().endswith((".png",".jpg",".jpeg",".bmp")):
            files.append(os.path.join(unlabeled,f))
            labels.append(-1)

if len(files) == 0:
    print("No real-world images found. Create folders:\n  D:\\Pneumonia\\real_world\\NORMAL\n  D:\\Pneumonia\\real_world\\PNEUMONIA\nor place unlabeled images in real_world\\unlabeled")
    raise SystemExit(1)

probs = []
preds = []
true = []
per_model_means = defaultdict(list)
pre_stats_examples = []

for i,fp in enumerate(files):
    print(f"[{i+1}/{len(files)}] {os.path.basename(fp)}")
    try:
        res = predict_image(fp, verbose=False, debug=True)
    except Exception as e:
        print("  ERROR predicting:", e)
        continue

    p = float(res.get("meta_prob", res.get("meta_prob_raw", 0.0)))
    label = int(res.get("label", 0))
    probs.append(p)
    preds.append(label)
    t = labels[i]
    true.append(t)
    # collect per-model means for this image
    for st in res.get("preprocess_stats", []):
        key = f"model_{st.get('model_index')}"
        per_model_means[key].append(st.get("mean", 0.0))
    # store first few preprocess stats to inspect
    if len(pre_stats_examples) < 5:
        pre_stats_examples.append({"file":fp, "preprocess_stats":res.get("preprocess_stats")})

# convert arrays, compute metrics (only where true label available)
probs = np.array(probs)
preds = np.array(preds)
true_arr = np.array(true)
has_label = true_arr >= 0
if has_label.sum() > 0:
    acc = (preds[has_label] == true_arr[has_label]).mean()
    print("\nDataset accuracy (real-world, only files with labels): {:.4f}".format(acc))
    # per-class mean prob
    for cls in (0,1):
        mask = has_label & (true_arr==cls)
        if mask.sum()>0:
            print(f" mean meta_prob for true class {cls} (N={mask.sum()}): {probs[mask].mean():.4f}")
    print("Confusion matrix:")
    from sklearn.metrics import confusion_matrix
    print(confusion_matrix(true_arr[has_label], preds[has_label]))
else:
    print("\nNo true labels provided. Showing overall stats only.")

# ECE on labeled subset if available, else on all
try:
    ece = compute_ece(probs[has_label] if has_label.sum()>0 else probs, true_arr[has_label] if has_label.sum()>0 else (preds))
    print("ECE:", ece)
except Exception as e:
    print("Could not compute ECE:", e)

# show per-model average preprocess mean for all images (helps spot scale/brightness shifts)
print("\nPer-model average preprocess mean (across images):")
for k,v in sorted(per_model_means.items()):
    print(f"  {k}: mean={np.mean(v):.4f}  std={np.std(v):.4f}  n={len(v)}")

print("\nExample preprocess stats for first few images:")
print(json.dumps(pre_stats_examples, indent=2, default=str))

# Save results for later inspection
out = {"files": [os.path.basename(x) for x in files], "probs": probs.tolist(), "preds": preds.tolist(), "true": true, "per_model_means": {k: [float(x) for x in v] for k,v in per_model_means.items()}}
with open(os.path.join(REAL_DIR, "real_world_eval.json"), "w") as f:
    json.dump(out, f, indent=2)
print("\nSaved JSON summary to:", os.path.join(REAL_DIR, "real_world_eval.json"))
