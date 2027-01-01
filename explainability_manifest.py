"""Reproducibility manifest for explainability artefacts included in this package.

The CSV/NPY outputs in Explainability_Stage2/ are the executed outputs used by the
revised manuscript. Exact methods and SHAP sample budgets are recorded in
Explainability_Stage2/environment_and_protocol.json. This manifest intentionally
avoids claiming that a single rerun script reproduces outputs without the original
model constructors and data preprocessing objects from the corresponding scripts.
"""
from pathlib import Path
import json
ROOT = Path(__file__).resolve().parents[1]
protocol = json.loads((ROOT / "Explainability_Stage2" / "environment_and_protocol.json").read_text())
print(json.dumps(protocol, indent=2))
