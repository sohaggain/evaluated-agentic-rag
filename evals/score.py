"""Turns the saved answers into the numbers of the README.

python evals/score.py --split test answers-*.jsonl
"""

import argparse
import json
import random
import re
import statistics
import string
from collections import Counter
from typing import Any

from common import RESULTS, questions

Row = dict[str, Any]


def norm(text: str) -> list[str]:
    """The usual SQuAD and MuSiQue normalisation."""
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def f1(answer: str, gold: str) -> float:
    a, g = norm(answer), norm(gold)
    same = sum((Counter(a) & Counter(g)).values())
    return 2 * same / (len(a) + len(g)) if same else 0.0


def is_right(answer: str, golds: list[str]) -> bool:
    """An accepted answer, in the same words or inside a slightly longer reply."""
    a = f" {' '.join(norm(answer))} "
    return any(f1(answer, g) >= 0.6 or (norm(g) and f" {' '.join(norm(g))} " in a) for g in golds)


def judge(row: Row, q: Row, text: str, answered: bool) -> dict[str, float]:
    right = answered and q["answerable"] and is_right(text, q["answers"])
    return {
        "right": float(right),
        "wrong": float(answered and not right),
        "f1": max(f1(text, g) for g in q["answers"]) if answered and q["answerable"] else 0.0,
        "found": len(set(row["shown"]) & set(q["needed"])) / len(q["needed"]),
    }


def percent(values: list[float]) -> float:
    return round(100 * statistics.fmean(values), 1) if values else 0.0


def summary(rows: list[Row], by_id: dict[str, Row]) -> Row:
    marks = []
    for r in rows:
        q = by_id[r["id"]]
        marks.append((q, judge(r, q, r["answer"], r["status"] == "answered")))
    can = [m for q, m in marks if q["answerable"]]
    cannot = [m for q, m in marks if not q["answerable"]]
    given = [m for _, m in marks if m["right"] or m["wrong"]]
    return {
        "questions": len(rows),
        "counts": {
            "right": int(sum(m["right"] for m in can)),
            "wrong": int(sum(m["wrong"] for m in can)),
            "said_unknown": int(sum(1 - m["right"] - m["wrong"] for m in can)),
            "unanswerable_said_unknown": int(sum(1 - m["wrong"] for m in cannot)),
            "unanswerable_answered": int(sum(m["wrong"] for m in cannot)),
        },
        "answerable": {
            "right": percent([m["right"] for m in can]),
            "wrong": percent([m["wrong"] for m in can]),
            "said_unknown": percent([1 - m["right"] - m["wrong"] for m in can]),
            "f1": percent([m["f1"] for m in can]),
            "needed_passages_found": percent([m["found"] for m in can]),
        },
        "unanswerable_said_unknown": percent([1 - m["wrong"] for m in cannot]),
        "right_when_it_answers": percent([m["right"] for m in given]),
    }


def gain(a: list[Row], b: list[Row], by_id: dict[str, Row], key: str) -> Row:
    """Difference between two systems on the same answerable questions, with a 95% paired bootstrap interval."""
    second = {r["id"]: judge(r, by_id[r["id"]], r["answer"], r["status"] == "answered")[key] for r in b}
    first = {r["id"]: judge(r, by_id[r["id"]], r["answer"], r["status"] == "answered")[key] for r in a}
    pairs = [first[i] - second[i] for i in first if i in second and by_id[i]["answerable"]]
    draw = random.Random(1)
    means = sorted(statistics.fmean(draw.choices(pairs, k=len(pairs))) for _ in range(5000))
    return {"points": percent(pairs), "interval": [round(100 * means[125], 1), round(100 * means[4874], 1)]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="+")
    parser.add_argument("--split", default="test", choices=["tune", "test"])
    parser.add_argument("--model", default="")
    parser.add_argument("--out")
    args = parser.parse_args()
    by_id = {q["id"]: q for q in questions(args.split)}
    rows = [json.loads(line) for name in args.files for line in open(name)]
    systems = {s: [r for r in rows if r["system"] == s] for s in dict.fromkeys(r["system"] for r in rows)}
    result: Row = {"split": args.split, "model": args.model, "systems": {}}
    for name, mine in systems.items():
        if len({r["id"] for r in mine}) != len(mine) or len(mine) != len(by_id):
            print(f"warning: {name} has {len(mine)} answers for {len(by_id)} questions")
        row = summary(mine, by_id)
        row["answers_stopped_by_checks"] = sum(
            any(x["rejected"] for x in r["steps"]) or "“" in r["reason"] for r in mine
        )
        row["failed"] = sum(r["status"] == "failed" for r in mine)
        row["searches"] = round(statistics.fmean(sum(not s["again"] for s in r["steps"]) for r in mine), 2)
        row["tokens"] = round(statistics.fmean(r["tokens_in"] + r["tokens_out"] for r in mine))
        row["median_seconds"] = round(statistics.median(r["seconds"] for r in mine), 1)
        row["by_hops"] = {
            str(h): percent(
                [
                    judge(r, q, r["answer"], r["status"] == "answered")["right"]
                    for r in mine
                    if (q := by_id[r["id"]])["answerable"] and len(q["needed"]) == h
                ]
            )
            for h in (2, 3, 4)
        }
        result["systems"][name] = row
        print(name, json.dumps(row))
    if "agentic" in systems:
        result["agentic_minus"] = {
            other: {key: gain(systems["agentic"], systems[other], by_id, key) for key in ("right", "found")}
            for other in systems
            if other != "agentic"
        }
        print(json.dumps(result["agentic_minus"]))
    if args.out:
        RESULTS.mkdir(exist_ok=True)
        (RESULTS / args.out).write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
