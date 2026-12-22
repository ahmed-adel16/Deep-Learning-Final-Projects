"""Local HC3 detector demo. Run from Project2 with python app.py."""
import os
from functools import lru_cache
from pathlib import Path
from time import perf_counter

os.environ.setdefault("HF_HOME", str(Path(".cache/huggingface").resolve()))
from flask import Flask, render_template, request
import pandas as pd
import torch
from models import load, encode, clean, device

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100000
scores = pd.read_csv("files/evaluation/scores.csv")
splits = pd.read_csv("files/dataset/splits.csv")
counts = splits.split.value_counts() * 2
names = ["RNN", "LSTM", "BERT", "RoBERTa"]

@lru_cache(maxsize=1)
def model_for(file):
    return load(file)

@app.route("/", methods=["GET", "POST"])
@torch.inference_mode()
def index():
    text = request.form.get("text", "")
    name = request.form.get("name", "LSTM")
    variant = request.form.get("variant", "raw")
    if name not in names or variant not in ["raw", "clean"]:
        return "Unknown model or text version.", 400
    rows = scores[(scores.name == name) & (scores.variant == variant)]
    metrics = rows.iloc[0] if len(rows) else None
    prediction = probability = elapsed = error = None
    if request.method == "POST":
        if not text.strip() or len(text) > 20000:
            error = "Enter a text between 1 and 20,000 characters."
        elif metrics is None:
            error = "This experiment has not completed."
        else:
            model, tokenizer, mode = model_for(metrics.file)
            start = perf_counter()
            prepared = clean(text) if mode == "clean" else text
            ids, mask = encode([prepared], tokenizer)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device=='cuda' and hasattr(model,'base')):
                probability = model(ids.to(device), mask.to(device)).float().sigmoid().item()
            elapsed = (perf_counter() - start) * 1000
            prediction = "AI-generated" if probability >= .5 else "Human-written"
    return render_template("index.html", names=names, name=name, variant=variant,
                           text=text, metrics=metrics, counts=counts, device=device,
                           prediction=prediction, probability=probability, elapsed=elapsed, error=error)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5051)
