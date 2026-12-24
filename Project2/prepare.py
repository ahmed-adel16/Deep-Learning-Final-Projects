import json
import re
from functools import lru_cache
from pathlib import Path
from urllib.request import urlretrieve

import nltk
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

nltk.data.path.insert(0, str(Path("files/dataset/nltk_data").resolve()))
lemma = nltk.WordNetLemmatizer()


@lru_cache(None)
def stops():
    return set(nltk.corpus.stopwords.words("english"))


@lru_cache(200000)
def root(word):
    return lemma.lemmatize(word)


def clean(text):
    words = re.findall(r"[^\W_]+", text.lower())
    stop_words = stops()
    cleaned = []
    for word in words:
        if word not in stop_words:
            cleaned.append(root(word))
    return " ".join(cleaned)


def first_answer(answers):
    for answer in answers:
        if answer and answer.strip():
            return answer
    return None


# Each question and its two answers travel together.
def prepare():
    Path("files/dataset").mkdir(parents=True, exist_ok=True)
    for corpus in ["stopwords", "wordnet"]:
        if not Path(f"files/dataset/nltk_data/corpora/{corpus}.zip").exists():
            nltk.download(
                corpus, download_dir="files/dataset/nltk_data", raise_on_error=True
            )
    if not Path("files/dataset/all.jsonl").exists():
        urlretrieve(
            "https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/main/all.jsonl",
            "files/dataset/all.jsonl",
        )
    rows = []
    with open("files/dataset/all.jsonl", encoding="utf8") as file:
        for i, line in enumerate(file):
            item = json.loads(line)
            human = first_answer(item["human_answers"])
            ai = first_answer(item["chatgpt_answers"])
            if human and ai:
                rows.append([i, item["source"], item["question"], human, ai])
    pairs = pd.DataFrame(rows, columns=["id", "source", "question", "human", "ai"])

    # Merge groups even when A shares a question with B and B shares an answer with C.
    parent = list(range(len(rows)))

    def group(i):
        while parent[i] != i:
            i = parent[i]
        return i

    seen = {}
    for i, (_, _, q, h, a) in enumerate(rows):
        for text in [q, h, a]:
            key = " ".join(text.lower().split())
            first = seen.setdefault(key, i)
            parent[group(i)] = group(first)
    pairs["group"] = [group(i) for i in range(len(rows))]
    folds = StratifiedGroupKFold(10, shuffle=True, random_state=42)
    for k, (_, idx) in enumerate(folds.split(pairs, pairs.source, pairs.group)):
        if k == 0:
            split = "validation"
        elif k in [1, 2]:
            split = "test"
        else:
            split = "train"
        pairs.loc[idx, "split"] = split
    pairs[["id", "source", "group", "split"]].to_csv(
        "files/dataset/splits.csv", index=False
    )
    data = pairs.melt(["id", "source", "split"], ["human", "ai"], value_name="raw")
    data["label"] = (data.variable == "ai").astype(int)
    data["words"] = data.raw.str.split().str.len()
    data["clean"] = data.raw.map(clean)
    data.to_json("files/dataset/answers.jsonl", orient="records", lines=True)
    print(
        data.groupby(["split", "label"]).words.agg(
            ["size", "median", "mean", "max"]
        )
    )
    print(pd.crosstab(pairs.source, pairs.split))


if __name__ == "__main__":
    prepare()
