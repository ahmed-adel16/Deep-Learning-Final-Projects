import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from models import device, epoch, load, loader
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def logs():
    rows = []
    for file in sorted(Path("files/training/runs").glob("*.json")):
        rows.append(json.loads(file.read_text()))
    history = pd.DataFrame(rows)
    history["file"] = history.file.str.replace(chr(92), "/", regex=False)
    history.to_csv("files/training/history.csv", index=False)
    return history


def evaluate(names):
    history = logs()
    Path("files/evaluation").mkdir(parents=True, exist_ok=True)
    data = pd.read_json("files/dataset/answers.jsonl", lines=True)
    test = data[data.split == "test"].copy()
    test["length"] = pd.cut(
        test.words, [0, 50, 150, float("inf")], labels=["short", "medium", "long"]
    )
    scores, details = [], []
    for name in names:
        for variant in ["raw", "clean"]:
            runs = history[(history.name == name) & (history.variant == variant)]
            best = runs.loc[runs.val_accuracy.idxmax()]
            model, tok, _ = load(best.file)
            batches = loader(test, variant, tok)
            start = time.perf_counter()
            _, acc, probabilities = epoch(model, batches)
            ms = 1000 * (time.perf_counter() - start) / len(test)
            del model
            result = test[["id", "source", "length", "words", "label"]].copy()
            result["name"], result["variant"] = name, variant
            result["probability"] = probabilities
            result["prediction"] = (result.probability >= 0.5).astype(int)
            actual, predicted = result.label, result.prediction
            result["correct"] = actual == predicted
            details.append(result)
            tn, fp, fn, tp = confusion_matrix(
                actual, predicted, labels=[0, 1]
            ).ravel()
            scores.append(
                dict(
                    name=name,
                    variant=variant,
                    validation=best.val_accuracy,
                    accuracy=acc,
                    precision=precision_score(actual, predicted, zero_division=0),
                    recall=recall_score(actual, predicted),
                    specificity=tn / (tn + fp),
                    f1=f1_score(actual, predicted),
                    ms=ms,
                    tn=tn,
                    fp=fp,
                    fn=fn,
                    tp=tp,
                    file=best.file,
                    device=device,
                )
            )
    scores = pd.DataFrame(scores)
    scores.to_csv("files/evaluation/scores.csv", index=False)
    details = pd.concat(details)
    details.to_csv("files/evaluation/predictions.csv", index=False)
    for field in ["source", "length"]:
        table = details.groupby(
            ["name", "variant", field], observed=True
        ).correct.agg(["size", "sum", "mean"])
        table["errors"] = table["size"] - table["sum"]
        table.to_csv("files/evaluation/" + field + ".csv")
    return scores


def error_figures():
    scores = pd.read_csv("files/evaluation/scores.csv")
    for name, runs in scores.groupby("name", sort=False):
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.5), layout="constrained")
        for ax, row in zip(axes, runs.itertuples()):
            matrix = [[row.tn, row.fp], [row.fn, row.tp]]
            largest = max(row.tn, row.tp, row.fp, row.fn)
            ax.imshow(matrix, cmap="Greens", vmin=0, vmax=largest)
            for i in range(2):
                for j in range(2):
                    ax.text(
                        j,
                        i,
                        str(matrix[i][j]),
                        ha="center",
                        va="center",
                        color="white" if matrix[i][j] > largest / 2 else "black",
                    )
            ax.set(
                xticks=[0, 1],
                yticks=[0, 1],
                xticklabels=["Human", "AI"],
                yticklabels=["Human", "AI"],
                xlabel="Predicted",
                ylabel="Actual",
                title=name + " / " + row.variant,
            )
        fig.savefig(f"files/evaluation/{name}_matrix.png", dpi=160)
        plt.close(fig)
    for field in ["source", "length"]:
        data = pd.read_csv("files/evaluation/" + field + ".csv")
        data["model"] = data.name + " / " + data.variant
        chart = data.pivot(index=field, columns="model", values="mean") * 100
        ax = chart.plot.bar(
            figsize=(10, 4),
            rot=15,
            ylim=(0, 100),
            color=plt.cm.tab20.colors[: len(chart.columns)],
        )
        ax.set_ylabel("Accuracy (%)")
        ax.legend(fontsize=7, ncol=2, loc="lower right")
        ax.figure.tight_layout()
        ax.figure.savefig(f"files/evaluation/{field}.png", dpi=160)
        plt.close(ax.figure)


def figures(history):
    for (name, variant), runs in history.groupby(["name", "variant"]):
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained")
        for key, g in runs.groupby(["lr", "drop", "head", "tune"]):
            label = f"{key[0]} / {key[1]} / {key[2]}" + (" tuned" if key[3] else "")
            for ax, metric in zip(axes, ["loss", "accuracy"]):
                (line,) = ax.plot(g.epoch, g[metric], label=label)
                ax.plot(g.epoch, g["val_" + metric], "--", color=line.get_color())
                ax.set(xlabel="Epoch", ylabel=metric, xticks=[1, 2, 3])
        axes[0].legend(fontsize=6)
        controlled = runs[
            (runs["drop"] == 0.2) & (~runs.tune) & (runs["head"] != "small")
        ]
        controlled.groupby("lr").val_accuracy.max().plot.bar(
            ax=axes[2], rot=0, color="teal"
        )
        axes[2].set(
            xlabel="Learning rate", ylabel="Best validation accuracy", ylim=(0, 1)
        )
        fig.suptitle(
            f"{name} / {variant}     Solid = training, dashed = validation"
        )
        fig.savefig(f"files/training/{name}_{variant}.png", dpi=150)
        plt.close(fig)

    if Path("files/evaluation/scores.csv").exists():
        error_figures()


if __name__ == "__main__":
    print(evaluate(["RNN", "LSTM", "BERT", "RoBERTa"]))
    figures(logs())
