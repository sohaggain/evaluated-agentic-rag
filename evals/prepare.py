"""Builds the test from the MuSiQue development set (Trivedi et al., 2022, CC BY 4.0).

python evals/prepare.py musique_ans_v1.0_dev.jsonl

400 questions, drawn with a fixed seed: 100 to tune on, 300 that are only used for the final numbers.
All their paragraphs form one pool to search. In one question of five, the paragraph that holds the answer
is taken out of the pool, so the only right reply is "I don't know".
"""

import gzip
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent / "data"
SIZES = {"tune": 100, "test": 300}


def norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def passage_id(p: dict) -> str:
    return hashlib.sha256(f"{p['title']}\n{p['paragraph_text']}".encode()).hexdigest()[:12]


def main(source: str) -> None:
    with open(source) as f:
        rows = sorted((json.loads(line) for line in f), key=lambda r: r["id"])
    random.Random(2027).shuffle(rows)
    rows = rows[: sum(SIZES.values())]
    pool = {passage_id(p): p for r in rows for p in r["paragraphs"]}

    questions = []
    for i, r in enumerate(rows):
        by_idx = {p["idx"]: passage_id(p) for p in r["paragraphs"]}
        needed = list(dict.fromkeys(by_idx[s["paragraph_support_idx"]] for s in r["question_decomposition"]))
        split = "tune" if i < SIZES["tune"] else "test"
        names = [r["answer"], *r["answer_aliases"]]
        questions.append({"id": r["id"], "split": split, "question": r["question"], "answers": names, "needed": needed})

    used = Counter(n for q in questions for n in q["needed"])
    removed: set[str] = set()
    for split, size in SIZES.items():
        left = size // 5
        for q in (q for q in questions if q["split"] == split):
            last = q["needed"][-1]
            title, answers = pool[last]["title"], [norm(a) for a in q["answers"]]
            # Other paragraphs of the same article, or that connect the answer to it, could give the answer away.
            gone = {
                k
                for k, p in pool.items()
                if k == last
                or (
                    any(f" {a} " in f" {norm(p['paragraph_text'])} " for a in answers)
                    and (p["title"] == title or norm(title) in norm(p["paragraph_text"]))
                )
            }
            if left and len(answers[0]) > 2 and all(used[g] == (g in q["needed"]) for g in gone):
                q["answerable"] = False
                removed |= gone
                left -= 1
            else:
                q["answerable"] = True
        assert left == 0
    for q in questions:
        assert q["answerable"] == (not set(q["needed"]) & removed)

    HERE.mkdir(exist_ok=True)
    with open(HERE / "questions.jsonl", "w") as f:
        f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in questions)
    passages = [
        {"id": k, "title": p["title"], "text": p["paragraph_text"]} for k, p in sorted(pool.items()) if k not in removed
    ]
    with (
        open(HERE / "passages.jsonl.gz", "wb") as raw,
        gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as z,
    ):
        z.write("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in passages).encode())
    hops = Counter((q["split"], len(q["needed"]), q["answerable"]) for q in questions)
    print(len(passages), "passages,", len(removed), "removed", sorted(hops.items()))


if __name__ == "__main__":
    main(sys.argv[1])
