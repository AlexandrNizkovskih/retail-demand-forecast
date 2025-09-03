import os, joblib, pandas as pd, numpy as np, yaml, matplotlib.pyplot as plt

CFG = yaml.safe_load(open("config.yaml","r",encoding="utf-8"))
DATA_PATH  = os.getenv("DATA_PATH","data/train.csv")
MODEL_PATH = CFG.get("model_path","model/model.pkl")
DATE_COL   = os.getenv("DATE_COL","date")
TARGET_COL = os.getenv("TARGET_COL","sales")
ID_COLS    = os.getenv("ID_COLS","store,item").split(",")

df = pd.read_csv(DATA_PATH, parse_dates=[DATE_COL]).sort_values(DATE_COL)

# выберем одну пару storeitem для визуализации
pair = tuple(df[ID_COLS].drop_duplicates().sample(1, random_state=42).values[0])
sub = df[(df[ID_COLS[0]]==pair[0]) & (df[ID_COLS[1]]==pair[1])].copy().sort_values(DATE_COL)

# лаги как в train.py
for L in (1,7,14):
    sub[f"lag_{L}"] = sub.groupby(ID_COLS)[TARGET_COL].shift(L)
sub["dow"]   = sub[DATE_COL].dt.dayofweek
sub["month"] = sub[DATE_COL].dt.month
sub = sub.dropna()

y = sub[TARGET_COL].astype("float32")
X = sub.drop(columns=[TARGET_COL])
if DATE_COL in X.columns:
    X = X.drop(columns=[DATE_COL])

model = joblib.load(MODEL_PATH)
pred = model.predict(X)

os.makedirs("report", exist_ok=True)
plt.figure()
plt.plot(sub[DATE_COL], y, label="actual")
plt.plot(sub[DATE_COL], pred, label="pred")
plt.legend(); plt.title(f"Example {ID_COLS}={pair}")
plt.xlabel("date"); plt.ylabel(TARGET_COL)
plt.savefig("report/ts_example.png", dpi=150); plt.close()

with open("report/metrics.md","w",encoding="utf-8") as f:
    f.write("# Отчёт по качеству (фрагмент)\n\n")
    f.write("- ts_example.png  пример факт vs прогноз для одной пары storeitem\n")

print("Готово: report/ts_example.png и простой metrics.md")