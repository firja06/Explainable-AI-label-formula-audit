"""Check the public archive without downloading data or fitting any models."""
import csv
import json
import hashlib
from collections import Counter
from pathlib import Path
from math import isclose

root = Path(__file__).resolve().parent


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads((root / path).read_text(encoding="utf-8-sig"))


def table(name, directory="results"):
    with (root / directory / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


for line in (root / "SHA256SUMS.txt").read_text().splitlines():
    digest, name = line.split("  ", 1)
    check(hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name)
notebook = read("notebooks/JAIC_Student_Stress_Label_Audit_Final.ipynb")
code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
check(len(code) == 32, "Code cell count")
for i, cell in enumerate(code, 1):
    compile("".join(cell["source"]), f"section {i}", "exec")
    check(not cell["outputs"], "Embedded output")
check(read("reproducibility/validation.json")["status"] == "PASS", "Run validation")
cfg = read("reproducibility/environment_manifest.json")["config"]
check(cfg["mode"] == "FULL" and cfg["seeds"] == list(range(42, 47)), "Run configuration")
splits = read("reproducibility/train_test_indices.json")
folds = read("reproducibility/cv_validation_indices.json")
hold = table("holdout_results")
cv = table("repeated_cv_raw")
tuning = table("hyperparameter_tuning")
matrix = table("confusion_matrices")
check((len(hold), len(cv), len(tuning)) == (36, 1650, 135), "Experiment sizes")
for d, target in {"300": 23.33, "1100": 88.18, "3000": 92.33}.items():
    train, test = splits[d]["train"], splits[d]["test"]
    check(len(test) == int(d)//5 and sorted(train+test) == list(range(int(d))), d)
    check(len(folds[d]) == 50, "CV count")
    for i in range(0, 50, 5):
        check(sorted(sum(folds[d][i:i+5], [])) == sorted(train), "CV membership")
    models = {r["model"]: r for r in hold if r["dataset"] == d}
    check(len(models) == 12, "Holdout models")
    check(round(float(models["Tuned Stacking"]["Accuracy"])*100, 2) == target, d)
    counts = Counter(r["model"] for r in cv if r["dataset"] == d)
    check(set(counts) == set(models)-{"Tuned Stacking"} and set(counts.values()) == {50}, "CV models")
    check(sorted(Counter(r["model"] for r in tuning if r["dataset"] == d).values()) == [15]*3, "Search")
    for model, result in models.items():
        cells = [r for r in matrix if r["dataset"] == d and r["model"] == model]
        cm = {(r["actual"], r["prediction"]): int(r["count"]) for r in cells}
        labels = {a for a,b in cm}
        check(sum(cm.values()) == len(test), "Confusion matrix size")
        correct = sum(cm[a,a] for a in labels)
        f1 = sum(2*cm[a,a]/sum(cm[a,b]+cm[b,a] for b in labels) for a in labels)/len(labels)
        check(isclose(correct/len(test), float(result["Accuracy"])), model)
        check(isclose(f1, float(result["Macro_F1"])), model)
ab = table("ablation_results")
check(len(ab) == 33, "Ablation count")
for r in ab:
    if r["condition"] == "All 16":
        for k in ("Accuracy", "Macro_F1", "Balanced_Accuracy", "Macro_Precision", "Macro_Recall"):
            check(isclose(float(r[k]), float(models[r["model"]][k])), k)
    if "C=100.0" in r["model"]:
        check(round(float(r["Macro_F1"])*100, 2) == (26.60 if r["condition"] == "Non-formula 8" else 100), "LR")
r = next(r for r in table("formula_verification") if r["partition"] == "holdout")
check((r["n"], r["score_mismatch"], r["label_mismatch"]) == ("600", "0", "0"), "Formula")
sh = table("shap_stability", "explainability")
check(len(sh) == 10 and {int(r["seed"]) for r in sh if r["dataset"] == "3000" and float(r["formula_overlap"]) == 8} == set(cfg["seeds"]), "SHAP overlap")
print("PASS | Checksums, notebook syntax, splits, tuning, 36 holdouts, 1650 CV rows, ablation, formula and SHAP")
