import pandas as pd
from paths import RES
df = pd.read_csv(f"{RES}/metrics.csv")
g = df.groupby(["task", "w1", "epochs"])[["acc", "f1_macro", "p1", "r1", "f1_1"]].agg(["mean", "std"]).round(4)
print(g.to_string())