import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from prepare import clean
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

os.environ.setdefault("HF_HOME", str(Path(".cache/huggingface").resolve()))

device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cpu":
    torch.set_num_threads(4)
BASE = {
    "BERT": "google-bert/bert-base-uncased",
    "RoBERTa": "FacebookAI/roberta-base",
}
LIMIT = 96


def tokens(text):
    return re.findall(r"\w+|[^\w\s]", text)[:LIMIT]


def vocabulary(texts):
    counts = Counter()
    for text in texts:
        counts.update(tokens(text))

    # Reserve 0 for padding and 1 for unknown words.
    vocab = {}
    for index, (word, count) in enumerate(counts.most_common(10000), start=2):
        vocab[word] = index
    return vocab


def encode(texts, tokenizer):
    if isinstance(tokenizer, dict):
        # Zero means padding. One means unknown or empty.
        ids = torch.zeros(len(texts), LIMIT, dtype=torch.long)
        for i, text in enumerate(texts):
            row = []
            for word in tokens(text):
                row.append(tokenizer.get(word, 1))
            if not row:
                row = [1]
            ids[i, : len(row)] = torch.tensor(row)
        return ids, ids.ne(0).long()
    batch = tokenizer(
        list(texts),
        padding="max_length",
        truncation=True,
        max_length=LIMIT,
        return_tensors="pt",
    )
    return batch.input_ids, batch.attention_mask


class Recurrent(nn.Module):
    def __init__(self, name, size, drop):
        super().__init__()
        self.embedding = nn.Embedding(size, 32, padding_idx=0)
        if name == "RNN":
            self.memory = nn.RNN(32, 32, batch_first=True)
        else:
            self.memory = nn.LSTM(32, 32, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(32, 1))

    def forward(self, ids, mask):
        vectors = self.embedding(ids)
        outputs, _ = self.memory(vectors)
        # Read the last real word, before padding starts.
        last = mask.sum(1) - 1
        summary = outputs[torch.arange(len(ids), device=ids.device), last]
        return self.head(summary).squeeze(1)


class Transformer(nn.Module):
    def __init__(self, name, drop, head, tune):
        super().__init__()
        from transformers import AutoModel

        self.base = AutoModel.from_pretrained(BASE[name], add_pooling_layer=False)
        self.base.requires_grad_(False)
        self.tune = tune
        if tune:
            self.base.encoder.layer[-1].requires_grad_(True)
        layers = []
        width = 768
        sizes = [64]
        if head == "deep":
            sizes = [512, 256, 128, 64]
        for size in sizes:
            layers.extend([nn.Linear(width, size), nn.ReLU(), nn.Dropout(drop)])
            width = size
        self.head = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, ids, mask):
        # Frozen training already has the first token vector.
        if ids.is_floating_point():
            first = ids
        else:
            output = self.base(input_ids=ids, attention_mask=mask)
            first = output.last_hidden_state[:, 0]
        return self.head(first).squeeze(1)


# A frozen encoder gives the same vectors every epoch. Compute them once.
@torch.no_grad()
def features(base, batches, training):
    base.eval()
    vectors, labels = [], []
    for step, (ids, mask, y) in enumerate(batches):
        with torch.autocast(
            device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"
        ):
            output = base(input_ids=ids.to(device), attention_mask=mask.to(device))
        vectors.append(output.last_hidden_state[:, 0].float().contiguous().cpu())
        if step % 250 == 0:
            print("Extracting features", step, "/", len(batches), flush=True)
        labels.append(y)
    y = torch.cat(labels)
    return DataLoader(
        TensorDataset(torch.cat(vectors), torch.ones_like(y), y),
        batch_size=16,
        shuffle=training,
    )


def build(config, tokenizer):
    if config["name"] in BASE:
        model = Transformer(
            config["name"], config["drop"], config["head"], config["tune"]
        )
    else:
        model = Recurrent(config["name"], len(tokenizer) + 2, config["drop"])
    return model.to(device)


def loader(frame, variant, tokenizer, training=False):
    ids, mask = encode(frame[variant], tokenizer)
    labels = torch.tensor(frame.label.values, dtype=torch.float)
    dataset = TensorDataset(ids, mask, labels)
    batch_size = 128 if isinstance(tokenizer, dict) else 16
    return DataLoader(dataset, batch_size=batch_size, shuffle=training)


def epoch(model, batches, optimizer=None):
    training = optimizer is not None
    model.train(training)
    if hasattr(model, "base"):
        model.base.eval()
        if training and model.tune:
            model.base.encoder.layer[-1].train()
    total_loss = correct = 0
    probabilities = []
    with torch.set_grad_enabled(training):
        for step, (ids, mask, y) in enumerate(batches):
            y = y.to(device)
            mixed = (
                device == "cuda"
                and hasattr(model, "base")
                and not ids.is_floating_point()
            )
            with torch.autocast(
                device_type=device, dtype=torch.bfloat16, enabled=mixed
            ):
                logits = model(ids.to(device), mask.to(device))
                loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if mixed and step % 250 == 0:
                    print("Fine-tuning batch", step, "/", len(batches), flush=True)
            total_loss += loss.item() * len(y)
            batch_probs = logits.detach().float().sigmoid()
            predictions = batch_probs >= 0.5
            correct += (predictions == y).sum().item()
            probabilities.extend(batch_probs.cpu().tolist())
    n = len(batches.dataset)
    return total_loss / n, correct / n, probabilities


def fit(config, tokenizer, train, val, folder, start=None):
    torch.manual_seed(42)
    tag = "_".join(str(v) for v in config.values())
    model = build(config, tokenizer)
    if start:
        restore(model, start)
    params = {k: v for k, v in model.named_parameters() if v.requires_grad}
    optimizer = torch.optim.Adam(params.values(), lr=config["lr"])
    best_accuracy = -1
    for epoch_number in range(1, 4):
        file = folder / f"{tag}_{epoch_number}.pt"
        log = file.with_suffix(".json")
        if file.exists() and log.exists():
            row = json.loads(log.read_text())
            state = torch.load(file, map_location="cpu", weights_only=True)
            model.load_state_dict(state["weights"], strict=False)
            optimizer.load_state_dict(state["adam"])
        else:
            start_time = time.perf_counter()
            loss, accuracy, _ = epoch(model, train, optimizer)
            seconds = time.perf_counter() - start_time
            val_loss, val_accuracy, _ = epoch(model, val)
            row = dict(
                **config,
                epoch=epoch_number,
                loss=loss,
                accuracy=accuracy,
                val_loss=val_loss,
                val_accuracy=val_accuracy,
                seconds=seconds,
                file=str(file),
            )
            weights = {}
            for name, parameter in params.items():
                weights[name] = parameter.detach()
            checkpoint = dict(
                weights=weights, adam=optimizer.state_dict(), config=config
            )
            torch.save(checkpoint, file)
            log.write_text(json.dumps(row))
            print(tag, epoch_number, round(accuracy, 4), round(val_accuracy, 4))
        if row["val_accuracy"] > best_accuracy:
            best_accuracy = row["val_accuracy"]
            winner = file
    return winner


def restore(model, file):
    state = torch.load(file, map_location=device)["weights"]
    # Frozen layers already came from the pretrained model.
    model.load_state_dict(state, strict=False)


def experiment(names, folder="files/training/runs"):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data = pd.read_json("files/dataset/answers.jsonl", lines=True)
    train = data[data.split == "train"]
    val = data[data.split == "validation"]
    for name in names:
        for variant in ["raw", "clean"]:
            saved = list(folder.glob(f"{name}_{variant}_*.json"))
            expected = 15 if name in BASE else 9
            if len(saved) == expected and all(
                p.with_suffix(".pt").exists() for p in saved
            ):
                print(name, variant, "already complete", flush=True)
                continue
            if name in BASE:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(BASE[name])
                tokenizer.save_pretrained(folder / name)
            else:
                tokenizer = vocabulary(train[variant])
                (folder / f"{variant}.vocab").write_text(json.dumps(tokenizer))
            train_batches = loader(train, variant, tokenizer, True)
            validation_batches = loader(val, variant, tokenizer)
            if name in BASE:
                print("Preparing", name, variant, flush=True)
                base = Transformer(name, 0.2, "deep", False).base.to(device)
                train_tokens, validation_tokens = train_batches, validation_batches
                train_batches = features(base, train_batches, True)
                validation_batches = features(base, validation_batches, False)
                del base
            for lr, drop in [(0.001, 0.2), (0.0005, 0.2), (0.001, 0.5)]:
                config = dict(
                    name=name,
                    variant=variant,
                    lr=lr,
                    drop=drop,
                    head="deep" if name in BASE else "linear",
                    tune=False,
                )
                winner = fit(
                    config, tokenizer, train_batches, validation_batches, folder
                )
                if name in BASE and lr == 0.001 and drop == 0.2:
                    fit(
                        dict(config, head="small"),
                        tokenizer,
                        train_batches,
                        validation_batches,
                        folder,
                    )
                    fit(
                        dict(config, tune=True, lr=0.00002),
                        tokenizer,
                        train_tokens,
                        validation_tokens,
                        folder,
                        winner,
                    )


def load(file):
    file = Path(file)
    checkpoint = torch.load(file, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    if config["name"] in BASE:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(file.parent / config["name"])
    else:
        tokenizer = json.loads(
            (file.parent / (config["variant"] + ".vocab")).read_text()
        )
    model = build(config, tokenizer)
    model.load_state_dict(checkpoint["weights"], strict=False)
    return model.eval(), tokenizer, config["variant"]


@torch.no_grad()
def ai_probability(text, model, tokenizer, variant):
    if variant == "clean":
        text = clean(text)
    ids, mask = encode([text], tokenizer)
    with torch.autocast(
        device_type=device,
        dtype=torch.bfloat16,
        enabled=device == "cuda" and hasattr(model, "base"),
    ):
        logits = model(ids.to(device), mask.to(device))
    return logits.float().sigmoid().item()


def predict(text, file):
    model, tokenizer, variant = load(file)
    probability = ai_probability(text, model, tokenizer, variant)
    label = "AI" if probability >= 0.5 else "Human"
    return label, probability
