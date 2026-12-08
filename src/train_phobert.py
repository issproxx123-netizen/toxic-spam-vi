import sys, os
import numpy as np, pandas as pd, torch
from underthesea import word_tokenize
from paths import DATA, RES, MODELS
from datasets import Dataset
from sklearn.metrics import (f1_score, accuracy_score,
                             precision_recall_fscore_support, classification_report)
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer, DataCollatorWithPadding, set_seed)

task = sys.argv[1]
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 42
w1 = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0     # trọng số của nhãn 1
epochs = int(sys.argv[4]) if len(sys.argv) > 4 else 3
batch = int(sys.argv[5]) if len(sys.argv) > 5 else 16     # giảm nếu hết VRAM (xem hw_profile.py --probe-phobert)
maxlen = int(sys.argv[6]) if len(sys.argv) > 6 else 128
tag = f"{task}_s{seed}_w{w1:g}_e{epochs}"
set_seed(seed)

seg_path = f"{DATA}/{task}_seg.csv"                # lưu cache để khỏi tách từ lại
if os.path.exists(seg_path):
    df = pd.read_csv(seg_path)
else:
    print("Đang tách từ tiếng Việt (chỉ lần đầu)...")
    df = pd.read_csv(f"{DATA}/{task}.csv")
    df["seg"] = df["text"].map(lambda x: word_tokenize(x, format="text"))
    df.to_csv(seg_path, index=False, encoding="utf-8-sig")

tok = AutoTokenizer.from_pretrained("vinai/phobert-base")
def make(split):
    d = df[df["split"] == split][["seg", "label"]].rename(columns={"label": "labels"})
    ds = Dataset.from_pandas(d.reset_index(drop=True))
    return ds.map(lambda b: tok(b["seg"], truncation=True, max_length=maxlen),
                  batched=True, remove_columns=["seg"])
train_ds, val_ds, test_ds = make("train"), make("val"), make("test")

model = AutoModelForSequenceClassification.from_pretrained("vinai/phobert-base", num_labels=2)
model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32,
                                         lora_dropout=0.1, target_modules=["query", "value"]))

def metrics(p):
    pred = np.argmax(p.predictions, axis=1)
    return {"acc": accuracy_score(p.label_ids, pred),
            "f1_macro": f1_score(p.label_ids, pred, average="macro")}

class WTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        out = model(**inputs)
        w = torch.tensor([1.0, w1], device=out.logits.device)
        loss = torch.nn.functional.cross_entropy(out.logits, labels, weight=w)
        return (loss, out) if return_outputs else loss

args = TrainingArguments(
    output_dir=f"{MODELS}/runs/{tag}", num_train_epochs=epochs, learning_rate=2e-4,
    per_device_train_batch_size=batch, per_device_eval_batch_size=32, fp16=True,
    eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
    load_best_model_at_end=True, metric_for_best_model="f1_macro",
    logging_steps=100, report_to="none", seed=seed)

trainer = WTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                   data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)
trainer.train()

out = trainer.predict(test_ds)
pred = np.argmax(out.predictions, axis=1)
y = out.label_ids
print(f"==== TEST {tag} ====")
print(classification_report(y, pred, digits=4))

p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[1], zero_division=0)
row = {"tag": tag, "task": task, "seed": seed, "w1": w1, "epochs": epochs,
       "acc": accuracy_score(y, pred), "f1_macro": f1_score(y, pred, average="macro"),
       "p1": p[0], "r1": r[0], "f1_1": f[0]}
os.makedirs(RES, exist_ok=True)
mp = f"{RES}/metrics.csv"
pd.DataFrame([row]).to_csv(mp, mode="a", header=not os.path.exists(mp), index=False)

test_df = df[df["split"] == "test"].reset_index(drop=True)
test_df[["text", "label"]].assign(pred=pred).to_csv(
    f"{RES}/pred_{tag}.csv", index=False, encoding="utf-8-sig")