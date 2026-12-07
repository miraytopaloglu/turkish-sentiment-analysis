import time
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

MODEL_NAME = "dbmdz/bert-base-turkish-cased"


class TweetDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }


def train_berturk(
    csv_path="/content/clean_tweets_with_surpriz.csv",
    text_col="tweet",
    epochs=2,
    batch_size=32,
    lr=2e-5,
    save_dir=None,
):
    df = pd.read_csv(csv_path).dropna(subset=[text_col, "label"]).copy()
    df[text_col] = df[text_col].astype(str).str.strip()
    df = df[df[text_col].str.len() > 0].copy()
    df["label"] = df["label"].astype(int)

    label2id = {-1: 0, 0: 1, 1: 2}
    id2label = {0: -1, 1: 0, 2: 1}
    y_mapped = df["label"].map(label2id)

    X_train, X_test, y_train, y_test = train_test_split(
        df[text_col].tolist(), y_mapped.tolist(), test_size=0.20, random_state=42, stratify=y_mapped
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_loader = DataLoader(TweetDataset(X_train, y_train, tokenizer), batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(TweetDataset(X_test, y_test, tokenizer), batch_size=batch_size, shuffle=False)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    t0 = time.time()
    for ep in range(epochs):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            outputs.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += outputs.loss.item()
        print(f"Epoch {ep+1}/{epochs} | Loss: {total_loss / len(train_loader):.4f}")

    model.eval()
    preds_012 = []
    with torch.no_grad():
        for batch in test_loader:
            outputs = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            )
            preds_012.extend(torch.argmax(outputs.logits, dim=1).cpu().numpy())

    y_test_orig = [id2label[i] for i in y_test]
    preds_orig = [id2label[i] for i in preds_012]
    acc = accuracy_score(y_test_orig, preds_orig)
    f1 = f1_score(y_test_orig, preds_orig, average="macro")
    elapsed = round(time.time() - t0, 2)

    print(f"Girdi Sütunu: {text_col} | Test Acc: {acc:.4f} | Macro F1: {f1:.4f} ({elapsed} sn)")
    print(classification_report(y_test_orig, preds_orig, digits=4))

    if save_dir:
        model.save_pretrained(save_dir)
        tokenizer.save_pretrained(save_dir)

    return model, tokenizer


if __name__ == "__main__":
    train_berturk(text_col="tweet")
