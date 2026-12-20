import pandas as pd
from paths import RES
d = pd.read_csv(f"{RES}/tuning.csv")
hp_cols = ["task", "model", "emb", "hid", "drop", "lr", "batch", "maxlen", "minfreq", "w1"]
d = d.drop_duplicates(subset=hp_cols, keep="last")
cols = ["emb", "hid", "drop", "lr", "batch", "w1", "val_f1"]
for (t, m), g in d.groupby(["task", "model"]):
    print(f"\n== {t} / {m} ==")
    print(g.sort_values("val_f1", ascending=False).head(3)[cols].to_string(index=False))