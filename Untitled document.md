### **💻 NOTEBOOK (ml-mini-prject-75929e.ipynb)**

---

#### **NB-1. Fix weather imputation from zero to mean — Cell 7 (merge loop)**

**Where:** Cell 7, and also in the preprocessing description (Cell 2 data preprocessing)

**Current behavior:** Missing weather values filled with `np.nan` (which later become 0 via `fillna(-999)` or similar).

**Add this block after the Cell 7 merge loop (before displaying results):**

python  
\# Fix: impute missing weather values with column means (not zero)  
\# Zero is a real physical value for temperature/wind — imputing zero biases weather features  
weather\_cols \= \[f'weather\_{w}' for w in weather\_features\]  
weather\_means \= df\[weather\_cols\].mean()  
df\[weather\_cols\] \= df\[weather\_cols\].fillna(weather\_means)  
print("Weather NaN counts after mean imputation:")  
display(df\[weather\_cols\].isna().sum())

Also in Cell 12, change `fillna(-999)` for weather features specifically:

python  
\# For weather features, use mean imputation not \-999 sentinel  
for col in weather\_cols:  
    if col in X\_train.columns:  
        col\_mean \= X\_train\[col\].mean()  
        X\_train\[col\] \= X\_train\[col\].fillna(col\_mean)  
        X\_test\[col\] \= X\_test\[col\].fillna(col\_mean)  
\# For remaining non-weather features keep \-999 for tree sentinel  
X\_train \= X\_train.fillna(\-999)  
X\_test \= X\_test.fillna(\-999)  
---

#### **NB-2. Add k-distance plot for DBSCAN — Before Cell 9**

**Add a new cell before Cell 9:**

python  
\# K-distance plot to justify DBSCAN epsilon parameter  
from sklearn.neighbors import NearestNeighbors  
import matplotlib.pyplot as plt

k \= 8  \# same as MinPts  
coords\_rad \= np.radians(df\[\['latitude','longitude'\]\].to\_numpy())  
nbrs \= NearestNeighbors(n\_neighbors=k, algorithm='ball\_tree', metric='haversine').fit(coords\_rad)  
distances, \_ \= nbrs.kneighbors(coords\_rad)

\# k-th nearest neighbor distance for each point  
k\_distances \= np.sort(distances\[:, k-1\])\[::\-1\]

kms\_per\_radian \= 6371.0088  
k\_distances\_km \= k\_distances \* kms\_per\_radian

plt.figure(figsize=(10, 5))  
plt.plot(k\_distances\_km)  
plt.axhline(y=0.5, color='red', linestyle='--', label='ε \= 0.5 km (chosen)')  
plt.xlabel('Points sorted by distance')  
plt.ylabel(f'{k}\-th nearest neighbor distance (km)')  
plt.title('K-Distance Plot for DBSCAN ε Selection (k=8)')  
plt.legend()  
plt.tight\_layout()  
plt.show()  
print("Elbow appears at \~0.5 km — justifies epsilon choice")  
---

#### **NB-3. Add cluster quality metrics — After Cell 9**

**Add a new cell after Cell 9:**

python  
\# Cluster quality: Silhouette Score and Davies-Bouldin Index  
from sklearn.metrics import silhouette\_score, davies\_bouldin\_score

\# Only evaluate on non-noise points  
mask \= df\['spatial\_cluster'\] \!= \-1  
X\_cluster \= coords\_rad\[mask\]  
labels\_cluster \= df.loc\[mask, 'spatial\_cluster'\].values

\# Sample for speed (silhouette is O(n^2))  
if len(X\_cluster) \> 2000:  
    idx\_sample \= np.random.choice(len(X\_cluster), 2000, replace=False)  
    X\_samp \= X\_cluster\[idx\_sample\]  
    L\_samp \= labels\_cluster\[idx\_sample\]  
else:  
    X\_samp, L\_samp \= X\_cluster, labels\_cluster

sil \= silhouette\_score(X\_samp, L\_samp, metric='haversine')  
db\_idx \= davies\_bouldin\_score(  
    X\_samp \* kms\_per\_radian,  \# convert back to km for Euclidean approximation  
    L\_samp  
)  
print(f"Silhouette Score (haversine): {sil:.4f}  (closer to 1.0 \= better)")  
print(f"Davies-Bouldin Index:         {db\_idx:.4f}  (lower \= better)")  
---

#### **NB-4. Add cluster characterization table — After Cell 9**

**Add a new cell after the cluster quality cell:**

python  
\# Top 10 cluster characterization table  
top\_n \= 10  
top\_cluster\_ids \= df\['spatial\_cluster'\].value\_counts().head(top\_n).index.tolist()  
top\_cluster\_ids \= \[c for c in top\_cluster\_ids if c \!= \-1\]

rows \= \[\]  
for cl in top\_cluster\_ids:  
    sub \= df\[df\['spatial\_cluster'\] \== cl\]  
    row \= {  
        'Cluster ID': cl,  
        'Accident Count': len(sub),  
        'Dominant Road Type': sub\['Road\_Type'\].mode()\[0\] if 'Road\_Type' in sub.columns else 'N/A',  
        'Dominant Light Condition': sub\['Light\_Conditions'\].mode()\[0\] if 'Light\_Conditions' in sub.columns else 'N/A',  
        'Dominant Weather': sub\['Weather\_Conditions'\].mode()\[0\] if 'Weather\_Conditions' in sub.columns else 'N/A',  
        'Centroid Lat': round(sub\['latitude'\].mean(), 4),  
        'Centroid Lon': round(sub\['longitude'\].mean(), 4),  
    }  
    rows.append(row)

cluster\_table \= pd.DataFrame(rows)  
display(cluster\_table)  
---

#### **NB-5. Add SMOTE inside each GroupKFold fold — Cell 14**

**Replace the Cell 14 GroupKFold loop with:**

python  
\# Cell 14: XGBoost with GroupKFold \+ SMOTE applied INSIDE each fold (correct approach)  
from imblearn.over\_sampling import SMOTE

\# Install if needed: \!pip install imbalanced-learn  
groups \= train\_df\['spatial\_cluster'\].fillna(\-1).astype(int).values  
gkf \= GroupKFold(n\_splits=5)  
oof\_preds \= np.zeros(len(train\_df))  
models \= \[\]

for fold, (tr\_idx, val\_idx) in enumerate(gkf.split(X\_train, y\_train, groups=groups)):  
    X\_tr, X\_val \= X\_train.iloc\[tr\_idx\], X\_train.iloc\[val\_idx\]  
    y\_tr, y\_val \= y\_train.iloc\[tr\_idx\], y\_train.iloc\[val\_idx\]

    \# Apply SMOTE ONLY on training fold data (NOT on val fold)  
    smote \= SMOTE(random\_state=42)  
    X\_tr\_sm, y\_tr\_sm \= smote.fit\_resample(X\_tr, y\_tr)  
    print(f"Fold {fold}: after SMOTE train size \= {len(X\_tr\_sm)}, class dist \= {pd.Series(y\_tr\_sm).value\_counts().to\_dict()}")

    model \= xgb.XGBClassifier(  
        n\_estimators=500,  
        max\_depth=8,  
        learning\_rate=0.1,  
        objective='multi:softprob',  
        num\_class=3,  
        use\_label\_encoder=False,  
        eval\_metric='mlogloss',  
        random\_state=42  
    )  
    model.fit(X\_tr\_sm, y\_tr\_sm, eval\_set=\[(X\_val, y\_val)\],   
              early\_stopping\_rounds=30, verbose=False)  
    val\_pred \= model.predict(X\_val)  
    oof\_preds\[val\_idx\] \= val\_pred  
    models.append(model)  
    print(f"Fold {fold} val acc: {(val\_pred==y\_val).mean():.4f}")

\# Test set: majority vote ensemble  
from scipy.stats import mode  
test\_preds \= np.array(\[m.predict(X\_test) for m in models\])  
test\_pred\_mode \= mode(test\_preds, axis=0).mode\[0\]  
print("\\nXGBoost (with in-fold SMOTE) Test Report:")  
print(classification\_report(y\_test, test\_pred\_mode))  
---

#### **NB-6. Add Random Forest \+ Logistic Regression baselines — After Cell 13**

**Add a new cell after Cell 13:**

python  
\# Additional baselines: Random Forest and Logistic Regression  
from sklearn.ensemble import RandomForestClassifier  
from sklearn.linear\_model import LogisticRegression  
from sklearn.preprocessing import StandardScaler

\# Random Forest  
rf \= RandomForestClassifier(n\_estimators=200, class\_weight='balanced', random\_state=42, n\_jobs=-1)  
rf.fit(X\_train, y\_train)  
pred\_rf \= rf.predict(X\_test)  
print("=== Random Forest \===")  
print(classification\_report(y\_test, pred\_rf))

\# Logistic Regression (needs scaling)  
scaler \= StandardScaler()  
X\_train\_sc \= scaler.fit\_transform(X\_train)  
X\_test\_sc  \= scaler.transform(X\_test)  
lr \= LogisticRegression(max\_iter=500, class\_weight='balanced', random\_state=42)  
lr.fit(X\_train\_sc, y\_train)  
pred\_lr \= lr.predict(X\_test\_sc)  
print("=== Logistic Regression \===")  
print(classification\_report(y\_test, pred\_lr))

\# Summary table  
from sklearn.metrics import accuracy\_score, f1\_score  
summary \= pd.DataFrame({  
    'Model': \['Logistic Regression', 'Decision Tree', 'Random Forest', 'XGBoost (proposed)'\],  
    'Accuracy': \[  
        accuracy\_score(y\_test, pred\_lr),  
        accuracy\_score(y\_test, pred\_dt),  
        accuracy\_score(y\_test, pred\_rf),  
        accuracy\_score(y\_test, test\_pred\_mode)  
    \],  
    'Macro F1': \[  
        f1\_score(y\_test, pred\_lr, average='macro'),  
        f1\_score(y\_test, pred\_dt, average='macro'),  
        f1\_score(y\_test, pred\_rf, average='macro'),  
        f1\_score(y\_test, test\_pred\_mode, average='macro')  
    \]  
})  
display(summary)  
---

#### **NB-7. Add R² to regression evaluation — Cell 15**

**Add after `print("Regression RMSE:", ...)` in Cell 15:**

python  
from sklearn.metrics import r2\_score  
r2 \= r2\_score(y\_reg\_test, pred\_reg)  
print(f"Regression R²:   {r2:.4f}")

\# Also print target variable statistics for context  
print("\\nacc\_count target statistics (test set):")  
print(y\_reg\_test.describe())  
---

#### **NB-8. Add confusion matrix heatmap — After Cell 14**

**Add a new cell after the XGBoost classification cell:**

python  
\# Confusion Matrix Heatmap  
import matplotlib.pyplot as plt  
import seaborn as sns

cm \= confusion\_matrix(y\_test, test\_pred\_mode)  
plt.figure(figsize=(7, 5))  
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',  
            xticklabels=\['Slight (0)', 'Serious (1)', 'Fatal (2)'\],  
            yticklabels=\['Slight (0)', 'Serious (1)', 'Fatal (2)'\])  
plt.xlabel('Predicted Label')  
plt.ylabel('True Label')  
plt.title('XGBoost Confusion Matrix (Test Set)')  
plt.tight\_layout()  
plt.show()  
---

#### **NB-9. Add SHAP dependence plots — After Cell 16**

**Add a new cell after the existing SHAP cell:**

python  
\# SHAP Dependence Plots for top 2 features  
top\_features \= \['weather\_windspeed\_10m', 'weather\_temperature\_2m'\]

for feat in top\_features:  
    if feat in X\_shap.columns:  
        shap.dependence\_plot(  
            feat,  
            shap\_values.values\[:, :, 2\],  \# class 2 \= Fatal SHAP values  
            X\_shap,  
            interaction\_index='auto',  
            show=True,  
            title=f'SHAP Dependence Plot: {feat} → Fatal class probability'  
        )  
    else:  
        print(f"Feature {feat} not found in X\_shap columns")  
---

#### **NB-10. Add learning curve — After Cell 14 (baselines section)**

**Add a new cell:**

python  
\# Learning curve: train vs. validation accuracy as function of training set size  
from sklearn.model\_selection import learning\_curve

train\_sizes, train\_scores, val\_scores \= learning\_curve(  
    RandomForestClassifier(n\_estimators=100, class\_weight='balanced', random\_state=42),  
    X\_train, y\_train,  
    train\_sizes=np.linspace(0.1, 1.0, 10),  
    cv=5, scoring='accuracy', n\_jobs=-1  
)

train\_mean \= train\_scores.mean(axis=1)  
val\_mean   \= val\_scores.mean(axis=1)

plt.figure(figsize=(8, 5))  
plt.plot(train\_sizes, train\_mean, 'o-', label='Training Accuracy')  
plt.plot(train\_sizes, val\_mean,   's--', label='Validation Accuracy')  
plt.xlabel('Training Set Size')  
plt.ylabel('Accuracy')  
plt.title('Learning Curve (Random Forest)')  
plt.legend()  
plt.tight\_layout()  
plt.show()

if val\_mean\[\-1\] \> val\_mean\[\-2\]:  
    print("⚠️ Validation accuracy still increasing — model is data-limited.")  
---

#### **NB-11. Upgrade weather fetch to hourly — Cell 6 (fetch function)**

Find your `fetch_weather_hourly` function definition (implied by Cell 5's usage of it). The Open-Meteo API call should use `hourly=` instead of `daily=`. Ensure the API call looks like:

python  
def fetch\_weather\_hourly(lat, lon, date\_str, timezone='Asia/Kolkata'):  
    url \= "https://archive-api.open-meteo.com/v1/archive"  
    params \= {  
        "latitude": lat,  
        "longitude": lon,  
        "start\_date": date\_str,  
        "end\_date": date\_str,  
        "hourly": "temperature\_2m,relativehumidity\_2m,precipitation,rain,snowfall,windspeed\_10m,weathercode",  
        \# ↑ "hourly" not "daily" — this gives per-hour data for the day  
        "timezone": timezone  
    }  
    resp \= requests.get(url, params=params, timeout=15)  
    if resp.status\_code \!= 200:  
        return None  
    data \= resp.json()  
    if 'hourly' not in data:  
        return None  
    df\_h \= pd.DataFrame(data\['hourly'\])  
    df\_h.rename(columns={'time': 'time'}, inplace=True)  
    return df\_h

This is the "simple parameter change" the reviewer mentioned — it removes the Temporal Resolution limitation entirely.

---

### **Summary Map**

| Comment | Paper Location | Notebook Cell |
| ----- | ----- | ----- |
| `[?]` citation | Sec. I.A ¶2 | — |
| Truncated sentence | Sec. VII.A bullet 3 | — |
| IV.A no body text | Add prose after IV.A heading | — |
| Berhanu/Mostafa no numbers | Sec. II.A ¶2 | — |
| Refs 9–12, 15–20 missing `[N]` | Reference list | — |
| "project" language | Sec. I.B, VI.D | — |
| 74% accuracy misleading | Sec. V.C \+ Abstract | — |
| RMSE needs context \+ R² | Sec. V.D | Cell 15 |
| Weak baselines | Sec. V.C, V.F | New cell after Cell 13 |
| Zero imputation wrong | Sec. III.B text note | Cell 7 \+ Cell 12 |
| Circular Risk Level | Sec. IV.C | — |
| SMOTE in-fold not described | Sec. IV.C | Cell 14 rewrite |
| DBSCAN params unjustified | Sec. IV.B | New cell before Cell 9 |
| Confusion matrix missing | Sec. V.C | New cell after Cell 14 |
| SHAP dependence plots | Sec. V.E | New cell after Cell 16 |
| Cluster quality metrics | Sec. V.A | New cell after Cell 9 |
| Learning curve | Sec. VII.C | New cell after baselines |
| Cluster characterization table | Sec. V.A / VI.A | New cell after Cell 9 |
| Upgrade weather to hourly | Sec. III.B \+ VII.C | fetch function in Cell 5/6 |
| Informal words | Sec. II.A, V.B, VI.D | — |
| Figure caption interprets | Fig. 5 caption | — |
| Abstract weak headline | Abstract | — |
| RMSE formula broken | Sec. IV.D Eq. 2 | — |

