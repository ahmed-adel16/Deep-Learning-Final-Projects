import base64
import os
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import perf_counter

import pandas as pd
import torch
from flask import Flask, render_template, request
from flower_models import build
from PIL import Image, ImageOps
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
app = Flask(__name__)
app.config["TEMPLATES_AUTO_RELOAD"] = True
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
names = pd.read_csv(ROOT / "files/dataset/classes.csv").flower.tolist()
train = pd.read_csv(ROOT / "files/dataset/train.csv")
val = pd.read_csv(ROOT / "files/dataset/validation.csv")
counts = train.label.value_counts()
device = "cuda" if torch.cuda.is_available() else "cpu"
lock = Lock()
best = pd.read_csv(ROOT / "files/training/best.csv").set_index("name")
metrics = pd.read_csv(ROOT / "files/evaluation/results.csv").set_index("model")
cnns = {}
for name, row in best.iterrows():
    net = build(name, row.dropout, pretrained=False)
    weights = torch.load(ROOT / row.path, map_location="cpu", weights_only=True)
    net.load_state_dict(weights)
    cnns[name] = net.to(device).eval()

os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
from functools import lru_cache
from secrets import token_urlsafe

photos = {}


@lru_cache(maxsize=1)
def load_qwen():
    from transformers import (
        AutoProcessor,
        BitsAndBytesConfig,
        Qwen2_5_VLForConditionalGeneration,
    )

    checkpoint = "Qwen/Qwen2.5-VL-3B-Instruct"
    processor = AutoProcessor.from_pretrained(checkpoint, max_pixels=256 * 28 * 28)
    prompt = (ROOT / "files/evaluation/selected_prompt.txt").read_text()
    options = {}
    if device == "cuda":
        options = dict(
            device_map={"": 0},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16
            ),
        )
    qwen = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        checkpoint,
        dtype=torch.float16 if device == "cuda" else torch.float32,
        **options,
    ).eval()
    return processor, qwen, prompt


allowed = {name.casefold(): i for i, name in enumerate(names)}

transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def preview(image):
    photo = image.copy()
    photo.thumbnail((900, 900))
    buffer = BytesIO()
    photo.save(buffer, "JPEG", quality=88)
    return base64.b64encode(buffer.getvalue()).decode()


with Image.open(ROOT / train.path.iloc[0]) as sample:
    cover = preview(sample.convert("RGB"))


def page(**values):
    return render_template(
        "index.html",
        cover=cover,
        train=len(train),
        val=len(val),
        classes=len(names),
        metrics=metrics,
        counts=counts,
        device=device,
        **values,
    )


@app.errorhandler(413)
def too_large(error):
    return page(error="Choose an image smaller than 12 MB."), 413


@app.route("/", methods=["GET", "POST"])
@torch.inference_mode()
def index():
    if request.method == "GET":
        return page()
    upload = request.files.get("photo")
    if not upload:
        return page(error="Select a flower photo first."), 400
    try:
        with Image.open(upload.stream, formats=["PNG", "JPEG", "WEBP"]) as image:
            if image.width * image.height > 25000000:
                return page(error="Use a photo under 25 megapixels."), 400
            photo = ImageOps.exif_transpose(image).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        return page(error="Choose a readable JPG, PNG or WebP image."), 400
    with lock:
        results = compare(photo)
        token = token_urlsafe()
        upload.stream.seek(0)
        photos[token] = upload.stream.read()
        if len(photos) > 4:
            photos.pop(next(iter(photos)))
    return page(photo=preview(photo), results=results, token=token)


def compare(photo):
    results = {}
    batch = transform(photo).unsqueeze(0).to(device)
    probabilities = []
    for name, net in cnns.items():
        start = perf_counter()
        logits = net(batch)
        scores = logits.softmax(1)[0].cpu()
        elapsed = 1000 * (perf_counter() - start)
        probabilities.append(scores)
        results[name] = prediction(scores, elapsed)

    start = perf_counter()
    average = torch.stack(probabilities).mean(0)
    elapsed = 1000 * (perf_counter() - start)
    results["Ensemble"] = prediction(
        average, elapsed + sum(r["ms"] for r in results.values())
    )

    return results


@app.get("/qwen/<token>")
@torch.inference_mode()
def qwen_result(token):
    content = photos.get(token)
    if not content:
        return {"error": "Upload this photo again."}, 404
    with Image.open(BytesIO(content)) as image:
        photo = ImageOps.exif_transpose(image).convert("RGB")
    with lock:
        return ask_qwen(photo)


def ask_qwen(photo):
    processor, qwen, prompt = load_qwen()
    start = perf_counter()
    message = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": photo},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        message,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(device)
    tokens = qwen.generate(**inputs, max_new_tokens=24, do_sample=False)
    prompt_length = inputs.input_ids.shape[1]
    answer_tokens = tokens[0, prompt_length:]
    answer = processor.decode(answer_tokens, skip_special_tokens=True).strip()
    label = allowed.get(answer.casefold())
    return dict(
        answer=answer or "(empty)",
        label=label,
        ms=round(1000 * (perf_counter() - start)),
    )


def prediction(scores, elapsed):
    values, indices = scores.topk(5)
    top = []
    for index, score in zip(indices.tolist(), values):
        percent = float(score) * 100
        top.append((names[index], percent))
    return dict(answer=top[0][0], label=indices[0].item(), ms=elapsed, top=top)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050)
