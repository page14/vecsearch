"""SQuAD v1.1: Wikipedia paragraphs plus questions labeled with the paragraph that answers them.

Those labels are what make retrieval measurable (see eval.py).
Source: https://rajpurkar.github.io/SQuAD-explorer/ (CC BY-SA 4.0). Files are cached in data/rag.
"""
import json
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/"
FILES = ["train-v1.1.json", "dev-v1.1.json"]


def fetch(folder):
    """Download the two SQuAD files unless they are already there."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = folder / name
        if not path.exists():
            print(f"downloading {name} ...")
            tmp = path.with_suffix(".part")          # a stopped download is never mistaken for a file
            urllib.request.urlretrieve(URL + name, tmp)
            tmp.rename(path)


def load(folder):
    """Returns (passages, questions).

    passages:  [{"title", "text"}], each unique paragraph once; its position is its index id.
    questions: [{"question", "passage"}] from the dev split; "passage" is the right position."""
    passages, position, questions = [], {}, []
    for name in FILES:
        articles = json.loads((Path(folder) / name).read_text(encoding="utf-8"))["data"]
        for article in articles:
            for para in article["paragraphs"]:
                text = para["context"].strip()
                if text not in position:
                    position[text] = len(passages)
                    passages.append({"title": article["title"].replace("_", " "), "text": text})
                if name.startswith("dev"):
                    questions += [{"question": q["question"].strip(), "passage": position[text]}
                                  for q in para["qas"]]
    return passages, questions
