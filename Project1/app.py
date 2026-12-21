import base64
from io import BytesIO
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from flask import Flask, render_template, request
from PIL import Image, ImageOps
from torch import nn
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
names = pd.read_csv(ROOT / "classes.csv").flower.tolist()
train = pd.read_csv(ROOT / "train.csv")
val = pd.read_csv(ROOT / "validation.csv")
counts = train.label.value_counts()
best = pd.read_csv(ROOT / "best.csv").set_index("name").loc["ResNet"]
model = models.resnet18(weights=None)
model.fc = nn.Sequential(nn.Dropout(best.dropout), nn.Linear(512, len(names)))
model.load_state_dict(torch.load(ROOT / "runs" / best.path.split("/")[-1],
                                 map_location="cpu", weights_only=True))
model.eval()
transform = transforms.Compose([
    transforms.Resize((224, 224)), transforms.ToTensor(),
    transforms.Normalize([.485, .456, .406], [.229, .224, .225])
])

def preview(image):
    photo = image.copy()
    photo.thumbnail((900, 900))
    buffer = BytesIO()
    photo.save(buffer, "JPEG", quality=88)
    return base64.b64encode(buffer.getvalue()).decode()

with Image.open(ROOT / train.path.iloc[0]) as sample:
    cover = preview(sample.convert("RGB"))

def page(**values):
    return render_template("index.html", cover=cover, train=len(train), val=len(val),
                           classes=len(names), accuracy=best.val_acc, **values)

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
    start = perf_counter()
    scores, labels = model(transform(photo).unsqueeze(0)).softmax(1)[0].topk(5)
    elapsed = (perf_counter() - start) * 1000
    top = labels[0].item()
    predictions = [(names[i], float(score)*100) for i, score in zip(labels.tolist(), scores)]
    return page(photo=preview(photo), predictions=predictions, elapsed=elapsed,
                count=counts[top], label=top)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050)
