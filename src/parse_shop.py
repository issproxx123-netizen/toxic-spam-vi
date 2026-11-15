import json, glob
import pandas as pd

KEYS = {"content", "comment", "review", "review_content", "text"}

def walk(obj, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k.lower() in KEYS and isinstance(v, str) and len(v.split()) >= 3:
                out.append(v)
            else:
                walk(v, out)
    elif isinstance(obj, list):
        for x in obj:
            walk(x, out)

rows = []
for path in glob.glob("data/raw/shop_json/*.json"):
    texts = []
    walk(json.load(open(path, encoding="utf-8")), texts)
    rows += [{"source": "tiki", "file": path, "comment": t} for t in texts]

df = pd.DataFrame(rows).drop_duplicates("comment")
df.to_csv("data/raw/shop_comments.csv", index=False, encoding="utf-8-sig")
print(df.shape)
print(df.head(10))