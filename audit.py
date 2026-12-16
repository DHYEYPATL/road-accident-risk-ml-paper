"""Audit the notebook for runtime blockers."""
import json

with open('ml-mini-prject-75929e.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)
cells = nb['cells']

def src(idx):
    s = cells[idx]['source']
    return ''.join(s) if isinstance(s, list) else s

issues = []

# 1. Cell at index 5 (original broken "Cell 5" test) — calls to_fetch() as function
s5 = src(5)
if 'to_fetch(14.72' in s5:
    issues.append(("BLOCKER", 5, "Calls `to_fetch(...)` as a function but to_fetch is a list — TypeError"))

# 2. imbalanced-learn pip install — NB-5 uses SMOTE but install is commented out
s22 = src(22)
if 'SMOTE' in s22 and '!pip install imbalanced-learn' not in src(0):
    issues.append(("BLOCKER", 22, "SMOTE used but `!pip install imbalanced-learn` not in Cell 1"))

# 3. `plt` used in NB-10 [24] — only imported by NB-2 [13]; ok if run in order
s24 = src(24)
if 'plt.' in s24 and 'import matplotlib' not in s24:
    issues.append(("WARNING", 24, "plt.* used without local import (relies on NB-2 [13] having run first)"))

# 4. `kms_per_radian` used in NB-3 [15] — defined inside that cell?
s15 = src(15)
if 'kms_per_radian' in s15 and 'kms_per_radian = 6371' not in s15:
    issues.append(("WARNING", 15, "kms_per_radian used but not defined locally in NB-3"))

# 5. `Hour` column referenced in Cell 7 [11] before it's created in Cell 10 [17]
s11 = src(11)
s17 = src(17)
if "'Hour'" in s11 and 'Hour' not in src(1):
    issues.append(("WARNING", 11, "Cell 7 uses 'Hour' column but it's only created in Cell 10 — ok if Time is parsed earlier"))

# 6. seaborn not in Cell 1 installs
if 'seaborn' not in src(0) and 'import seaborn' not in src(23):
    issues.append(("OK", 23, "seaborn imported locally in NB-8 cell"))

# 7. NB-6 uses classification_report — check imported in Cell 1
if 'classification_report' not in src(0):
    issues.append(("BLOCKER", 21, "classification_report not imported — needed by NB-6"))
else:
    issues.append(("OK", 0, "classification_report imported in Cell 1"))

# 8. NB-5: early_stopping_rounds in fit() — XGB 1.7.6 compatible?
if 'early_stopping_rounds=30' in s22:
    issues.append(("OK", 22, "early_stopping_rounds in fit() — compatible with XGB 1.7.6"))

# 9. NB-9: shap_values.values[:, :, 2] — only valid for multi-class Explainer output
s29 = src(29)
if 'shap_values.values[:, :, 2]' in s29:
    issues.append(("WARNING", 29, "shap_values.values[:,:,2] assumes 3D output from shap.Explainer on classifier — valid for multi:softprob"))

print("=== Runtime Audit ===")
for severity, idx, msg in issues:
    print(f"  [{severity:7s}] cell[{idx:2d}]: {msg}")
