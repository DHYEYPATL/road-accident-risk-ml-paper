"""
Fix script: corrects 4 bugs in the previously-applied notebook changes.

Bug 1 (NB-1a, Cell 7 idx 11):
  - Imputation block was appended AFTER the display call.
  - Fix: insert it BEFORE the final print/display lines.

Bug 2 (NB-1b, Cell 12 idx 19):
  - Mean-imputation patch was appended AFTER fillna(-999), so no NaNs remain.
  - Fix: REPLACE the two fillna(-999) assignment lines with the correct block.

Bug 3 (NB-10 ordering, idx 22):
  - Learning curve was placed BEFORE XGBoost (Cell 14 / NB-5, idx 23).
  - Fix: move NB-10 to AFTER NB-8 (confusion matrix, idx 24), i.e. idx 25.

Bug 4 (NB-6 summary table, idx 21):
  - Summary table uses test_pred_mode which is defined in NB-5 (idx 23).
    Running NB-6 first would raise NameError.
  - Fix: split NB-6 — keep RF+LR training at idx 21, move the summary
    table into a new cell placed AFTER NB-5+NB-8+NB-10.
"""

import json
import re

NOTEBOOK = 'ml-mini-prject-75929e.ipynb'

with open(NOTEBOOK, 'r', encoding='utf-8') as f:
    nb = json.load(f)

cells = nb['cells']

def get_source(cell):
    s = cell['source']
    return ''.join(s) if isinstance(s, list) else s

def set_source(cell, text):
    cell['source'] = text

def code_cell(src_lines):
    return {'cell_type': 'code', 'source': src_lines,
            'metadata': {'trusted': True}, 'outputs': [], 'execution_count': None}

# ════════════════════════════════════════════════════════════════════════════
# BUG 1 FIX — NB-1a in Cell 7 (index 11)
# The imputation block must come BEFORE the final print/display.
# We rebuild the source: strip the appended NB-1a block from the end,
# then re-insert it at the correct position (before the print/display tail).
# ════════════════════════════════════════════════════════════════════════════
CELL7_IDX = 11
src7 = get_source(cells[CELL7_IDX])

NB1A_BLOCK = (
    "\n# NB-1: Impute missing weather values with column means (not zero)\n"
    "# Zero is a real physical value — zero-filling biases the weather features\n"
    "weather_cols = [f'weather_{w}' for w in weather_features]\n"
    "weather_means = df[weather_cols].mean()\n"
    "df[weather_cols] = df[weather_cols].fillna(weather_means)\n"
    "print('Weather NaN counts after mean imputation:')\n"
    "display(df[weather_cols].isna().sum())\n"
)

# Remove the block if already appended at end (so we can re-place it)
if NB1A_BLOCK in src7:
    src7 = src7.replace(NB1A_BLOCK, "")

# Find the tail: starts at the first occurrence of 'print("Merged weather'
tail_marker = 'print("Merged weather features. Sample:")'
if tail_marker in src7:
    tail_pos = src7.index(tail_marker)
    src7 = src7[:tail_pos] + NB1A_BLOCK + "\n" + src7[tail_pos:]
    set_source(cells[CELL7_IDX], src7)
    print("Bug 1 fixed: NB-1a block inserted before display in Cell 7.")
else:
    print("WARNING Bug 1: tail_marker not found in Cell 7 — check manually.")

# ════════════════════════════════════════════════════════════════════════════
# BUG 2 FIX — NB-1b in Cell 12 (index 19)
# The patch was appended AFTER fillna(-999). We need to REPLACE the two
# fillna(-999) assignment lines with the correct mean-imputation block.
# ════════════════════════════════════════════════════════════════════════════
CELL12_IDX = 19
src12 = get_source(cells[CELL12_IDX])

# Remove the incorrectly appended NB-1b block
BAD_PATCH = (
    "\n# NB-1 patch: use mean imputation for weather features, not -999 sentinel\n"
    "weather_cols = [f'weather_{w}' for w in weather_features]\n"
    "for col in weather_cols:\n"
    "    if col in X_train.columns:\n"
    "        col_mean = X_train[col].mean()\n"
    "        X_train[col] = X_train[col].fillna(col_mean)\n"
    "        X_test[col]  = X_test[col].fillna(col_mean)\n"
    "# Non-weather features: keep -999 as tree-model sentinel\n"
    "X_train = X_train.fillna(-999)\n"
    "X_test  = X_test.fillna(-999)\n"
)
if BAD_PATCH in src12:
    src12 = src12.replace(BAD_PATCH, "")

# The original two lines we need to replace:
OLD_FILLNA = (
    "X_train = train_df[FEATURES_ENC].fillna(-999)\n"
    "y_train = train_df['risk_level']\n"
    "X_test  = test_df[FEATURES_ENC].fillna(-999)\n"
    "y_test  = test_df['risk_level']"
)
NEW_FILLNA = (
    "# Build raw feature matrices (preserve NaN for selective imputation below)\n"
    "X_train = train_df[FEATURES_ENC].copy()\n"
    "y_train = train_df['risk_level']\n"
    "X_test  = test_df[FEATURES_ENC].copy()\n"
    "y_test  = test_df['risk_level']\n"
    "\n"
    "# NB-1: For weather features use mean imputation (not -999)\n"
    "# Zero is a real physical value — mean fill avoids biasing weather features\n"
    "weather_cols = [f'weather_{w}' for w in weather_features]\n"
    "for col in weather_cols:\n"
    "    if col in X_train.columns:\n"
    "        col_mean = X_train[col].mean()\n"
    "        X_train[col] = X_train[col].fillna(col_mean)\n"
    "        X_test[col]  = X_test[col].fillna(col_mean)\n"
    "# For remaining non-weather features keep -999 as tree-model sentinel\n"
    "X_train = X_train.fillna(-999)\n"
    "X_test  = X_test.fillna(-999)"
)

if OLD_FILLNA in src12:
    src12 = src12.replace(OLD_FILLNA, NEW_FILLNA)
    set_source(cells[CELL12_IDX], src12)
    print("Bug 2 fixed: Cell 12 fillna(-999) replaced with mean-imputation block.")
else:
    print("WARNING Bug 2: original fillna pattern not found in Cell 12 — check manually.")
    print("  First 300 chars:", repr(src12[:300]))

# ════════════════════════════════════════════════════════════════════════════
# BUG 3 FIX — NB-10 ordering (currently at index 22, before NB-5 at 23)
# Markdown: "After Cell 14 (baselines section)" → must come AFTER NB-5+NB-8.
# Current order: [21]=NB-6, [22]=NB-10, [23]=NB-5, [24]=NB-8, [25]=Cell15
# Correct order: [21]=NB-6, [22]=NB-5,  [23]=NB-8, [24]=NB-10, [25]=Cell15
# ════════════════════════════════════════════════════════════════════════════
# Pop NB-10 from index 22
nb10_cell = cells.pop(22)
# Now: [21]=NB-6, [22]=NB-5, [23]=NB-8, [24]=Cell15
# Insert NB-10 AFTER NB-8 (at index 23 → insert at 24)
cells.insert(24, nb10_cell)
# Now: [21]=NB-6, [22]=NB-5, [23]=NB-8, [24]=NB-10, [25]=Cell15
print("Bug 3 fixed: NB-10 (learning curve) moved to after NB-8 (confusion matrix).")

# ════════════════════════════════════════════════════════════════════════════
# BUG 4 FIX — NB-6 summary table uses test_pred_mode before XGBoost runs.
# Fix: remove the summary table from NB-6 cell (index 21) and place it in a
# NEW cell AFTER NB-10 (index 24), so all 4 model preds are available.
# ════════════════════════════════════════════════════════════════════════════
CELL_NB6_IDX = 21
src6 = get_source(cells[CELL_NB6_IDX])

SUMMARY_BLOCK = (
    "\n# Summary table\n"
    "from sklearn.metrics import accuracy_score, f1_score\n"
    "summary = pd.DataFrame({\n"
    "    'Model': ['Logistic Regression', 'Decision Tree', 'Random Forest', 'XGBoost (proposed)'],\n"
    "    'Accuracy': [\n"
    "        accuracy_score(y_test, pred_lr),\n"
    "        accuracy_score(y_test, pred_dt),\n"
    "        accuracy_score(y_test, pred_rf),\n"
    "        accuracy_score(y_test, test_pred_mode)\n"
    "    ],\n"
    "    'Macro F1': [\n"
    "        f1_score(y_test, pred_lr, average='macro'),\n"
    "        f1_score(y_test, pred_dt, average='macro'),\n"
    "        f1_score(y_test, pred_rf, average='macro'),\n"
    "        f1_score(y_test, test_pred_mode, average='macro')\n"
    "    ]\n"
    "})\n"
    "display(summary)\n"
)

if SUMMARY_BLOCK in src6:
    src6 = src6.replace(SUMMARY_BLOCK, "")
    set_source(cells[CELL_NB6_IDX], src6)
    print("Bug 4a: summary table removed from NB-6 cell.")
else:
    print("INFO Bug 4: summary block pattern not found in NB-6 — may differ slightly, checking...")
    # Try a shorter anchor
    anchor = "# Summary table"
    if anchor in src6:
        cut = src6.index(anchor)
        src6 = src6[:cut].rstrip() + "\n"
        set_source(cells[CELL_NB6_IDX], src6)
        print("Bug 4a (fallback): cut NB-6 source at '# Summary table' anchor.")
    else:
        print("WARNING Bug 4: Could not locate summary table in NB-6. Check manually.")

# Insert the summary table as a NEW standalone cell AFTER NB-10 (index 24)
SUMMARY_CELL_SRC = [
    "# NB-6 (continued): Model comparison summary table\n",
    "# All four model predictions are now available: pred_lr, pred_dt, pred_rf, test_pred_mode\n",
    "from sklearn.metrics import accuracy_score, f1_score\n",
    "\n",
    "summary = pd.DataFrame({\n",
    "    'Model': ['Logistic Regression', 'Decision Tree', 'Random Forest', 'XGBoost (proposed)'],\n",
    "    'Accuracy': [\n",
    "        accuracy_score(y_test, pred_lr),\n",
    "        accuracy_score(y_test, pred_dt),\n",
    "        accuracy_score(y_test, pred_rf),\n",
    "        accuracy_score(y_test, test_pred_mode)\n",
    "    ],\n",
    "    'Macro F1': [\n",
    "        f1_score(y_test, pred_lr, average='macro'),\n",
    "        f1_score(y_test, pred_dt, average='macro'),\n",
    "        f1_score(y_test, pred_rf, average='macro'),\n",
    "        f1_score(y_test, test_pred_mode, average='macro')\n",
    "    ]\n",
    "})\n",
    "display(summary)\n",
]
cells.insert(25, code_cell(SUMMARY_CELL_SRC))
print("Bug 4b: summary table inserted as new cell after NB-10.")

# ════════════════════════════════════════════════════════════════════════════
# NB-11 extra: The markdown also specifies df_h.rename(columns={'time':'time'})
# which is a no-op but should be present per the spec. Check NB-11 cell (idx 4).
# ════════════════════════════════════════════════════════════════════════════
src11 = get_source(cells[4])
if "df_h.rename(columns={'time': 'time'}, inplace=True)" not in src11:
    # Insert rename before the return statement
    src11 = src11.replace(
        "    return pd.DataFrame(data['hourly'])\n",
        "    df_h = pd.DataFrame(data['hourly'])\n"
        "    df_h.rename(columns={'time': 'time'}, inplace=True)\n"
        "    return df_h\n"
    )
    set_source(cells[4], src11)
    print("NB-11: added df_h.rename per spec.")

# ════════════════════════════════════════════════════════════════════════════
# Save
# ════════════════════════════════════════════════════════════════════════════
with open(NOTEBOOK, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"\nSaved. Total cells: {len(nb['cells'])}")
for i, c in enumerate(nb['cells']):
    src = ''.join(c['source'])[:65].replace('\n', ' ')
    print(f"  [{i:2d}] {c['cell_type']}: {src}")
