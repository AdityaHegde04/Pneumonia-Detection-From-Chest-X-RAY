# eval_quick.py
from pathlib import Path
from predict_pneumonia_fixed import predict_image

BASE = Path(r"D:\Pneumonia\test")  # folder with subfolders 'Pneumonia' and 'Normal'
labels = {"Pneumonia":1, "Normal":0}
tp=tn=fp=fn=0
total=0
for cls, true in labels.items():
    folder = BASE/cls
    if not folder.exists(): 
        print("Missing folder:", folder)
        continue
    for f in folder.glob("*.*"):
        res = predict_image(str(f), threshold=0.5, verbose=False)
        pred = res["label"]
        total += 1
        if pred==1 and true==1: tp+=1
        if pred==0 and true==0: tn+=1
        if pred==1 and true==0: fp+=1
        if pred==0 and true==1: fn+=1

print("total", total, "tp",tp,"tn",tn,"fp",fp,"fn",fn)
print("accuracy:", (tp+tn)/total if total else "N/A")

