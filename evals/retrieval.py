"""How many of the needed passages does one search find? No language model is used.

python evals/retrieval.py --split test
"""

import argparse
import json
import random
import statistics
import time

from common import RESULTS, library, questions

from agentic_rag.search import METHODS


def interval(values: list[float]) -> list[float]:
    """95% bootstrap interval of the mean, in percent."""
    draw = random.Random(1)
    means = sorted(statistics.fmean(draw.choices(values, k=len(values))) for _ in range(2000))
    return [round(100 * means[50], 1), round(100 * means[1949], 1)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["tune", "test"])
    split = parser.parse_args().split
    lib, asked = library(), [q for q in questions(split) if q["answerable"]]
    table = {}
    for method in METHODS:
        share: dict[int, list[float]] = {5: [], 10: [], 20: []}
        every: list[float] = []
        times = []
        for q in asked:
            start = time.perf_counter()
            found = [h.passage.source for h in lib.search(q["question"], 20, ["musique"], method)]
            times.append(time.perf_counter() - start)
            for k, values in share.items():
                values.append(len(set(found[:k]) & set(q["needed"])) / len(q["needed"]))
            every.append(float(set(q["needed"]) <= set(found[:20])))
        table[method] = {f"found_in_top_{k}": round(100 * statistics.fmean(v), 1) for k, v in share.items()} | {
            "interval_top_5": interval(share[5]),
            "all_needed_in_top_20": round(100 * statistics.fmean(every), 1),
            "median_ms": round(1000 * statistics.median(times)),
        }
        print(method, table[method], flush=True)
    RESULTS.mkdir(exist_ok=True)
    out = {"split": split, "questions": len(asked), "percent": table}
    (RESULTS / f"retrieval-{split}.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
