import os
import pandas as pd
import matplotlib.pyplot as plt
from paths import DATA, RES

os.makedirs(RES, exist_ok=True)
for task in ["toxic", "spam"]:
    p = f"{DATA}/{task}.csv"
    if not os.path.exists(p):
        continue
    df = pd.read_csv(p)
    df["n_words"] = df["text"].str.split().str.len()
    print(f"\n=== {task}: {len(df)} mẫu ===")
    print(df["label"].value_counts(normalize=True).round(3))
    print(df["n_words"].describe().round(1))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    df["label"].value_counts().sort_index().plot.bar(ax=ax[0], title=f"{task}: số lượng theo nhãn")
    df["n_words"].clip(upper=200).plot.hist(bins=40, ax=ax[1], title="Độ dài (số từ)")
    plt.tight_layout()
    plt.savefig(f"{RES}/eda_{task}.png", dpi=120)
    plt.close()