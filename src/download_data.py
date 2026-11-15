from datasets import load_dataset
import os

os.makedirs("data/raw", exist_ok=True)

sources = {
    "vihsd": "sonlam1102/vihsd",
    "victsd": "tarudesu/ViCTSD",
}

for name, repo in sources.items():
    try:
        ds = load_dataset(repo)
        print(f"\n=== {name} ===")
        print(ds)
        for split in ds.keys():
            df = ds[split].to_pandas()
            df.to_csv(f"data/raw/{name}_{split}.csv", index=False, encoding="utf-8-sig")
            print(split, df.shape, list(df.columns))
            print(df.head(3))
    except Exception as e:
        print(f"Lỗi khi tải {name}: {e}")