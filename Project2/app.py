"""Local HC3 detector demo. Run from Project2 with python app.py."""

from functools import lru_cache
from time import perf_counter

import pandas as pd
import torch
from flask import Flask, render_template, request
from models import ai_probability, device, load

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
            probability = ai_probability(text, model, tokenizer, mode)
            elapsed = (perf_counter() - start) * 1000
            prediction = "AI-generated" if probability >= 0.5 else "Human-written"
    return render_template(
        "index.html",
        names=names,
        name=name,
        variant=variant,
        text=text,
        metrics=metrics,
        counts=counts,
        device=device,
        prediction=prediction,
        probability=probability,
        elapsed=elapsed,
        error=error,
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5051)
