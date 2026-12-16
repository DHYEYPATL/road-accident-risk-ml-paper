"""
Fix runtime blockers:
  BLOCKER 1 - Cell[5]: calls to_fetch() as function → fix to use fetch_weather_hourly()
  BLOCKER 2 - Cell[22] NB-5: imbalanced-learn not installed → add to Cell[0] pip installs
  WARNING 3 - Cell[24] NB-10: add explicit plt import
  WARNING 4 - Cell[11] Cell 7: add Hour parsing from Time column at top of merge cell
"""
import json

with open('ml-mini-prject-75929e.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)
cells = nb['cells']

def get_src(cell):
    s = cell['source']
    return ''.join(s) if isinstance(s, list) else s

def set_src(cell, text):
    cell['source'] = text

# ════════════════════════════════════════════════════════════════════
# BLOCKER 1 FIX — Cell[5]: replace broken to_fetch() call
# ════════════════════════════════════════════════════════════════════
set_src(cells[5], (
    "import time\n"
    "\n"
    "# Test one sample API call to measure latency\n"
    "start = time.time()\n"
    "sample = fetch_weather_hourly(14.72, 78.61, '2018-01-04', timezone='Asia/Kolkata')\n"
    "end = time.time()\n"
    "\n"
    "single_call_time = end - start\n"
    "print(f'Approx time per API call: {single_call_time:.2f} seconds')\n"
    "\n"
    "# Use rounded coordinates + date_str from Cell 4\n"
    "to_fetch = df[['lat_r', 'lon_r', 'date_str']].drop_duplicates()\n"
    "to_fetch = [tuple(x) for x in to_fetch.to_numpy()]\n"
    "\n"
    "num_keys = len(to_fetch)\n"
    "total_time = single_call_time * num_keys\n"
    "print(f'Estimated total time for {num_keys} keys: {total_time:.0f} sec = {total_time/3600:.2f} hours')\n"
))
print("Blocker 1 fixed: Cell[5] now uses fetch_weather_hourly().")

# ════════════════════════════════════════════════════════════════════
# BLOCKER 2 FIX — Cell[0]: add imbalanced-learn to pip install line
# ════════════════════════════════════════════════════════════════════
src0 = get_src(cells[0])
if 'imbalanced-learn' not in src0:
    src0 = src0.replace(
        '!pip install xgboost==1.7.6 shap folium plotly geopandas requests scikit-learn pyarrow',
        '!pip install xgboost==1.7.6 shap folium plotly geopandas requests scikit-learn pyarrow imbalanced-learn'
    )
    set_src(cells[0], src0)
    print("Blocker 2 fixed: imbalanced-learn added to Cell[0] pip install.")
else:
    print("Blocker 2: imbalanced-learn already in Cell[0].")

# ════════════════════════════════════════════════════════════════════
# WARNING 3 FIX — Cell[24] NB-10: add explicit matplotlib import
# ════════════════════════════════════════════════════════════════════
src24 = get_src(cells[24])
if 'import matplotlib.pyplot as plt' not in src24:
    src24 = src24.replace(
        '# NB-10: Learning curve',
        'import matplotlib.pyplot as plt\n\n# NB-10: Learning curve'
    )
    set_src(cells[24], src24)
    print("Warning 3 fixed: matplotlib import added to NB-10 cell[24].")

# ════════════════════════════════════════════════════════════════════
# WARNING 4 FIX — Cell[11] Cell 7: parse Hour from Time at cell start
# The 'Hour' column is created in Cell 10 but Cell 7 references it.
# Add a guard at the top of Cell 7 to extract Hour from Time if missing.
# ════════════════════════════════════════════════════════════════════
src11 = get_src(cells[11])
HOUR_GUARD = (
    "# Ensure 'Hour' column exists — parsed from 'Time' column (HH:MM format)\n"
    "if 'Hour' not in df.columns:\n"
    "    df['Hour'] = pd.to_datetime(df['Time'], format='%H:%M', errors='coerce').dt.hour.fillna(0).astype(int)\n"
    "\n"
)
if "if 'Hour' not in df.columns" not in src11:
    src11 = HOUR_GUARD + src11
    set_src(cells[11], src11)
    print("Warning 4 fixed: Hour guard added at top of Cell 7 (cell[11]).")

# ════════════════════════════════════════════════════════════════════
# Save
# ════════════════════════════════════════════════════════════════════
with open('ml-mini-prject-75929e.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
print("\nAll runtime fixes saved.")
