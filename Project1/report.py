"""Build the visual Project 1 report from the saved experiments."""
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image as PILImage, ImageOps
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, Table, PageBreak, Spacer
from reportlab.lib.utils import ImageReader

FILES = Path("files")
DATA = FILES / "dataset"
TRAINING = FILES / "training"
EVAL = FILES / "evaluation"
GREEN = colors.HexColor("#174b3b")
PALE = colors.HexColor("#e9f1e8")
INK = colors.HexColor("#243d35")
WIDTH = 492

styles = getSampleStyleSheet()
for key in ["Title", "Heading1", "Heading2", "BodyText"]:
    styles[key].textColor = INK
styles["Title"].fontSize = 26
styles["Title"].leading = 30
styles["Heading1"].fontSize = 20
styles["Heading1"].leading = 25
styles["Heading2"].fontSize = 13
styles["Heading2"].leading = 17
styles["BodyText"].fontSize = 10.5
styles["BodyText"].leading = 15

story = []

def heading(text):
    story.append(Paragraph(text, styles["Heading2"]))

def paragraph(text):
    story.append(Paragraph(text, styles["BodyText"]))

def page(title, intro=None):
    if story:
        story.append(PageBreak())
    story.append(Paragraph(title, styles["Heading1"]))
    if intro:
        paragraph(intro)

def image(file, width):
    w, h = ImageReader(file).getSize()
    return Image(file, width=width, height=width*h/w)

def picture(file, width=WIDTH):
    story.append(image(file, width))
    story.append(Spacer(1, 6))

def table(headers, rows, widths=None):
    data = [headers] + rows
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    t.setStyle([
        ("BACKGROUND", (0, 0), (-1, 0), GREEN),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PALE, colors.white]),
        ("TEXTCOLOR", (0, 1), (-1, -1), INK),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
    ])
    story.append(t)
    story.append(Spacer(1, 6))

def plot(fig, width=WIDTH):
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=160, bbox_inches="tight", pad_inches=.15)
    plt.close(fig)
    buffer.seek(0)
    picture(buffer, width)

def footer(canvas, doc):
    canvas.setFillColor(GREEN)
    canvas.rect(60, 754, WIDTH, 3, fill=1, stroke=0)
    canvas.setFont("Helvetica", 9)
    canvas.drawString(60, 34, "Alexandria National University  |  Deep Learning  |  Project 1")
    canvas.drawRightString(552, 34, str(doc.page))

names = pd.read_csv(DATA / "classes.csv").flower
train = pd.read_csv(DATA / "train.csv")
val = pd.read_csv(DATA / "validation.csv")
complete = (EVAL / "results.csv").exists()

# 1. The goal and the dataset.
story.append(Paragraph("Flower classification", styles["Title"]))
paragraph("Deep Learning Project 1 | Petals to the Metal")
heading("What are we building?")
paragraph("A program that looks at a photo of a flower and predicts which of 104 species it belongs to. We train and compare four image models, try Qwen-VL, and combine the four image models into one ensemble.")
picture(DATA / "samples.png", 355)
heading("Our dataset")
table(["Flower classes", "Training", "Validation", "Test"], [
    [str(len(names)), f"{len(train):,}", f"{len(val):,}", "3,712"]
], [123]*4)
paragraph("The original folders are numbered 0 to 103. Each number matches a flower name in Classes.txt. We split the original 12,753 training pictures into 80% for learning and 20% for checking the models, using seed 42 and keeping class proportions similar. The separate test set is used for the final comparison.")
picture(DATA / "distribution.png", WIDTH)
paragraph("Some flowers appear much more often than others. For example, the original training set has 18 alpine sea holly photos and 782 iris photos.")

# 2. Image preparation, with an illustration from the real data.
page("How the program learns", "First, we prepare each image for the network.")
photo = PILImage.open(train.path.iloc[0]).convert("RGB")
fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.5))
resized = photo.resize((224, 224))
for ax, pic, label in zip(axes, [photo, resized, ImageOps.mirror(resized).rotate(12)],
                          ["Original photo", "Resize to 224 x 224", "Example augmentation"]):
    ax.imshow(pic)
    ax.set_title(label, fontsize=10, color="#174b3b")
    ax.axis("off")
plot(fig)
paragraph("All 16,465 source pictures are 192 x 192 PNGs. We resize them to 224 x 224, convert pixels to numbers from 0 to 1 and normalize them using ImageNet values. During selected training runs, we flip or rotate photos by up to 15 degrees to expose the model to more views. Validation and test images have no random changes.")
heading("Learning from pictures")
table(["Step", "What happens"], [
    ["1. Input", "A batch of 16 photos enters the CNN."],
    ["2. Predict", "The CNN produces a score for each of the 104 types."],
    ["3. Check", "Cross entropy measures the error against the correct label."],
    ["4. Learn", "Backpropagation and Adam adjust the weights to reduce error."],
    ["5. Repeat", "One pass through the whole training set is one epoch."]
], [94, 398])
heading("Our custom CNN")
table(["Image", "Conv + pool", "Conv + pool", "Conv + pool", "Prediction"], [
    ["3 x 224 x 224", "32 x 112 x 112", "64 x 56 x 56", "128 x 28 x 28", "104 scores"]
], [100, 100, 100, 100, 92])
paragraph("Convolutions learn features such as edges and shapes. ReLU helps learn more complex patterns, batch normalization stabilizes activations, and pooling makes the image representation smaller. We average the final features and use dropout and a linear layer to produce the 104 scores.")
paragraph("After each epoch, we save the weights and log its settings, loss, accuracy and training time. The best validation score selects the test checkpoint.")

# 3. Model design and training setup.
page("The models we compare")
table(["Model", "How it works"], [
    ["Custom CNN", "Three convolution blocks. Learns from scratch."],
    ["VGG11", "Layers of small filters learn increasingly complex features."],
    ["ResNet18", "Shortcut connections help the network learn features."],
    ["GoogLeNet", "Parallel filters detect patterns at different sizes."],
    ["Qwen-VL", "Looks at a photo and answers a question about its name."],
    ["Ensemble", "Averages the probabilities from the four CNNs."]
], [106, 386])
heading("Training the three pretrained CNNs")
table(["Frozen backbone", "Fine-tuning"], [
    ["Train the new 104-class output layer.", "Continue training the last block and output layer."],
    ["Keep earlier weights fixed.", "Start from the best frozen checkpoint."]
], [246, 246])
paragraph("VGG11, ResNet18 and GoogLeNet start from ImageNet weights. We train the last VGG feature block, ResNet layer4 and GoogLeNet inception5b during fine-tuning. We keep earlier layers fixed to preserve useful image features.")
heading("Experiment settings")
table(["Setting", "Learning rate", "Dropout"], [
    ["Baseline", "0.001", "0.3"],
    ["Smaller learning step", "0.0003", "0.3"],
    ["More regularization", "0.001", "0.5"]
], [220, 136, 136])
paragraph("Learning rate controls the size of weight updates. Dropout randomly skips some features during training. We change one setting at a time. Custom CNN runs with and without augmentation. Each pretrained CNN runs frozen and then fine-tuned with augmentation.")
table(["Training stages", "Epochs per stage", "Saved checkpoints"], [["24", "3", "72"]], [164]*3)
paragraph("Hardware: Intel Core i5-10400F, RTX 5050 (8 GB), PyTorch 2.12.0 with CUDA 13.0. Batch size: 16.")

if (TRAINING / "history.csv").exists():
    logs = pd.read_csv(TRAINING / "history.csv")
    best = pd.read_csv(TRAINING / "best.csv")

    # 4. Comparison of every configuration. Pair both stages for visibility.
    page("What changed during training",
         "Validation accuracy tells us which settings to keep. Every entry below is the best of three epochs for that run.")
    summary = logs.groupby(["name", "lr", "dropout", "stage", "augment"]).val_acc.max()
    rows = []
    for name in ["Custom", "VGG", "ResNet", "GoogLeNet"]:
        for lr, drop in [(0.001,.3), (.0003,.3), (.001,.5)]:
            if name == "Custom":
                left = summary[name,lr,drop,"scratch",False]
                right = summary[name,lr,drop,"scratch",True]
            else:
                left = summary[name,lr,drop,"frozen",True]
                right = summary[name,lr,drop,"fine",True]
            rows.append([name, str(lr), str(drop), f"{left:.2%}", f"{right:.2%}", f"{100*(right-left):+.2f}"])
    table(["CNN", "Rate", "Dropout", "Before*", "After*", "Change (pp)"], rows, [96,72,70,82,82,90])
    paragraph("* Custom: no augmentation / augmentation. Other CNNs: frozen / fine-tuned. pp = percentage points.")
    heading("What we found")
    paragraph("<b>Fine-tuning helped.</b> All three pretrained CNNs improved when their final feature block was trained. ResNet18 improved from 64.25% to 83.81% with the smaller learning rate.")
    paragraph("<b>For this short run, augmentation reduced the custom CNN's best accuracy.</b> It fell from 23.25% to 22.66% in the baseline. Longer runs could behave differently.")
    paragraph("<b>Best settings.</b> The three pretrained models achieved their best validation accuracy with learning rate 0.0003 and dropout 0.3. The custom CNN's best setting was 0.001, dropout 0.3 and no augmentation.")

    # 5. The four selected curves.
    page("Learning curves",
         "Loss shows how much the model is getting wrong. Accuracy shows the share of correct answers. During learning, loss should generally fall and accuracy rise.")
    for row in best.itertuples():
        paragraph(f"<b>{row.name}</b> | Best validation accuracy {row.val_acc:.2%}")
        picture(row.path.rsplit("_", 1)[0] + ".png", 312)
    paragraph("The custom CNN rose from 17.60% to 23.25%. The pretrained models improved much faster.")

if complete:
    results = pd.read_csv(EVAL / "results.csv").set_index("model")
    # 6. Final measured results.
    page("Which model performed best?", "All methods were evaluated on the same 3,712 test images after model and prompt selection.")
    ranked = results.sort_values("accuracy")
    fig, ax = plt.subplots(figsize=(7.5, 2.9))
    ax.barh(ranked.index, ranked.accuracy * 100,
            color=["#174b3b" if m == "Ensemble" else "#88a994" for m in ranked.index])
    for i, score in enumerate(ranked.accuracy*100):
        ax.text(score+1, i, f"{score:.2f}%", va="center", fontsize=10)
    ax.set_xlim(0,105)
    ax.set_xlabel("Correct predictions (%)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    plot(fig)
    table(["Model", "Accuracy", "Macro F1", "ms/photo", "Invalid"], [
        [m, f"{r.accuracy:.2%}", f"{r.macro_f1:.3f}", f"{r.ms_per_image:.2f}", f"{r.invalid:.2%}"]
        for m,r in results.iterrows()
    ], [108,96,96,96,96])
    paragraph("<b>Accuracy</b> = percentage of correct predictions. <b>Macro F1</b> balances finding the correct species and avoiding wrong guesses, giving each species equal weight. Higher is better. <b>ms/photo</b> = average processing time, including preparation but excluding model loading. CNN test batches contain 16 images and Qwen batches contain 4.")
    heading("The winner")
    paragraph("The ensemble recognized 3,232 flowers correctly (87.07%), 119 more than ResNet18 (83.86%). ResNet18 is a good fast individual model. The ensemble takes longer because it runs all four CNNs.")

    # 7. Qwen and ensemble explained.
    page("Two other ways to predict")
    heading("Qwen-VL")
    paragraph("We give Qwen a picture and ask, \"What flower is this? Give only its common name.\" The second prompt asks it to choose from the 104 allowed names. We do not train it on our flowers. This is called zero-shot classification. We use 4-bit weights to fit the model on the 8 GB GPU.")
    picture(EVAL / "Qwen_examples.png", 365)
    table(["Prompt tested on validation", "Accuracy", "Invalid names"], [
        ["Basic flower name question",
         f"{(pd.read_csv(EVAL/'qwen_validation_basic.csv').prediction == val.label).mean():.2%}",
         f"{(pd.read_csv(EVAL/'qwen_validation_basic.csv').prediction == -1).mean():.2%}"],
        ["Choose from the 104 names",
         f"{(pd.read_csv(EVAL/'qwen_validation_constrained.csv').prediction == val.label).mean():.2%}",
         f"{(pd.read_csv(EVAL/'qwen_validation_constrained.csv').prediction == -1).mean():.2%}"]
    ], [272,110,110])
    paragraph("We selected the basic prompt because it had higher validation accuracy. On test, Qwen reached 36.23% accuracy. Any reply outside the allowed names counts as wrong. Its test invalid rate was 56.57%.")
    heading("CNN ensemble")
    table(["Custom", "VGG11", "ResNet18", "GoogLeNet"], [["104 scores"]*4], [123]*4)
    table(["Average the four probability lists", "Choose the largest average"], [["104 averaged probabilities", "The predicted flower"]], [246]*2)
    paragraph("Each CNN gets an equal vote through its probabilities. Different models can make different mistakes, so averaging can improve the answer.")

    # 8-10. Two models per page with actual examples and matrices.
    for left, right in [("Custom","VGG"),("ResNet","GoogLeNet"),("Ensemble","Qwen")]:
        page("Understanding model mistakes",
             "The top row of each photo group shows correct answers. The bottom row shows errors. Matrix rows are true classes, columns are predicted classes, and the diagonal contains correct answers. Darker cells mean more examples. Column 104 records invalid names.")
        for model in [left, right]:
            heading(f"{model} | {results.loc[model,'accuracy']:.2%} accuracy")
            t = Table([[image(EVAL / f"{model}_examples.png", 275),
                        image(EVAL / f"{model}_matrix.png", 208)]],
                      colWidths=[282,210], hAlign="LEFT")
            t.setStyle([("VALIGN",(0,0),(-1,-1),"MIDDLE"),
                        ("LEFTPADDING",(0,0),(-1,-1),0),
                        ("RIGHTPADDING",(0,0),(-1,-1),0)])
            story.append(t)
            first_pair = results.loc[model,"confused"].split(" | ")[0]
            paragraph("Most common valid mix-up: " + first_pair.replace("->", "predicted as") + ".")
        if left == "Custom":
            paragraph("The custom CNN mixes similar flowers frequently. VGG recognizes more flowers correctly, as shown by the stronger diagonal in its matrix.")
        elif left == "ResNet":
            paragraph("Flower shape, color and background can look similar across species. A photo with an unclear flower center or small bloom can be difficult to classify.")
        else:
            paragraph("In the ensemble examples, a small pink primrose among leaves is predicted as wild rose, and a bee covers the center of another flower. Qwen often uses a broader name, such as geranium for wild geranium.")

# 11. Delivery.
page("Conclusion and running the project")
if complete:
    heading("What we learned")
    paragraph("The ensemble gave the best test accuracy (87.07%). Fine-tuning improved the pretrained CNNs. The custom CNN is a useful starting point, and Qwen can recognize flowers without our training, but many of its answers do not match our 104 names.")
    paragraph("We used one data split, three epochs per stage and a small set of settings. More training could improve the results. A photo outside the known classes can still receive a prediction, so a high model score is not a guarantee.")
heading("Try our local app")
paragraph("Run <font name='Courier'>python app.py</font> from Project1, then open http://127.0.0.1:5050. Upload a flower photo and choose any of the six model tabs. The CNNs show their five highest scores, the time taken and how common the predicted species is in training. Qwen returns a name.")
heading("Where to find the project work")
table(["File or folder", "Purpose"], [
    ["01_Data.ipynb", "Read images, split data and prepare inputs"],
    ["02_CNNs.ipynb", "Train CNNs, compare settings and save weights"],
    ["03_Evaluation.ipynb", "Test Qwen prompts, evaluate all six methods"],
    ["app.py", "Predict flower names from uploaded photos"],
    ["files/dataset/", "Class mapping, split tables and data plots"],
    ["files/training/", "24 experiment logs and training curves"],
    ["files/evaluation/", "Test predictions, metrics and confusion matrices"],
    ["REFERENCES.txt", "Dataset, Qwen model and checkpoint downloads"]
], [165,327])
heading("Resources")
references = [
    ("GitHub project", "https://github.com/ahmed-adel16/Deep-Learning-Final-Projects/tree/main/Project1"),
    ("Course dataset", "https://drive.google.com/drive/folders/1sP-dbbxmPKFSSk3aOuZtF3wMkvRsZz3e"),
    ("Qwen model", "https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct"),
    ("Custom CNN and GoogLeNet weights", "https://drive.google.com/file/d/1J3PH4GoHd32whNi27vWc6QJ9PUfgxbIR/view"),
    ("ResNet18 and VGG11 weights", "https://drive.google.com/file/d/1bh3sMP3leEcSZOzTk9YkPsHwSQfnHojO/view"),
]
for title, link in references:
    paragraph(f'<link href="{link}" color="#174b3b"><u>{title}</u></link>')

output = FILES / "Report.pdf" if complete else Path("archive/Interim_Report.pdf")
output.parent.mkdir(exist_ok=True)
SimpleDocTemplate(str(output), pagesize=(612,792), leftMargin=60, rightMargin=60,
                  topMargin=53, bottomMargin=50).build(story, onFirstPage=footer, onLaterPages=footer)
