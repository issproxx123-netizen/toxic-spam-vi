import pandas as pd
from huggingface_hub import hf_hub_download

path = hf_hub_download(repo_id="visolex/ViSpamReviews",
                       filename="ViSpamReviews.csv", repo_type="dataset")
df = pd.read_csv(path)
df.to_csv("data/raw/vispamreviews.csv", index=False, encoding="utf-8-sig")
print(df.shape)
print(df.columns.tolist())
print(df.head())
for c in df.columns:
    if df[c].nunique() < 10:
        print(df[c].value_counts())