import sys
import numpy as np, pandas as pd
from underthesea import word_tokenize
from datasets import Dataset
from sklearn.metrics import f1_score, accuracy_score, classification_report
from peft import LoraConfig, get_peft_model, TaskType
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer, DataCollatorWithPadding)

task = sys.argv[1]
df = pd.read_csv(f"data/processed/{task}.csv")
print("Đang tách từ tiếng Việt (vài phút)...")
df["seg"] = df["text"].map(lambda x: word_tokenize(x, format="text"))

tok = AutoTokenizer.from_pretrained("vinai/phobert-base")
def make(split):
    d = df[df["split"] == split][["seg", "label"]].rename(columns={"label": "labels"})
    ds = Dataset.from_pandas(d.reset_index(drop=True))
    return ds.map(lambda b: tok(b["seg"], truncation=True, max_length=128),
                  batched=True, remove_columns=["seg"])
train_ds, val_ds, test_ds = make("train"), make("val"), make("test")

model = AutoModelForSequenceClassification.from_pretrained("vinai/phobert-base", num_labels=2)
model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32,
                                         lora_dropout=0.1, target_modules=["query", "value"]))
model.print_trainable_parameters()

def metrics(p):
    pred = np.argmax(p.predictions, axis=1)
    return {"acc": accuracy_score(p.label_ids, pred),
            "f1_macro": f1_score(p.label_ids, pred, average="macro")}

args = TrainingArguments(
    output_dir=f"models/phobert_{task}", num_train_epochs=3, learning_rate=2e-4,
    per_device_train_batch_size=16, per_device_eval_batch_size=32, fp16=True,
    eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
    load_best_model_at_end=True, metric_for_best_model="f1_macro",
    logging_steps=50, report_to="none")
import torch

class WTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        out = model(**inputs)
        w = torch.tensor([1.0, 3.0] if task == "toxic" else [1.0, 1.0],
                         device=out.logits.device)   # chỉ bài độc hại mới tăng trọng số nhãn 1
        loss = torch.nn.functional.cross_entropy(out.logits, labels, weight=w)
        return (loss, out) if return_outputs else loss

trainer = WTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                   data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)
trainer.train()

out = trainer.predict(test_ds)
pred = np.argmax(out.predictions, axis=1)
print("==== TEST ====")
print(classification_report(out.label_ids, pred, digits=4))
trainer.save_model(f"models/phobert_{task}/final")