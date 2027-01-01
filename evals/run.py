"""Asks the questions and saves every answer. Slow: a small model on a CPU needs about a minute per question.

python evals/run.py --split test --system agentic --shard 0/20 --out answers.jsonl
"""

import argparse
import json
from typing import Any

from common import library, questions

from agentic_rag.agent import Agent
from agentic_rag.llm import LLM

# One search is what most RAG chatbots do. "wide" gives one search as many passages as four searches can show.
SYSTEMS: dict[str, dict[str, Any]] = {
    "simple": {"method": "vector", "max_searches": 1, "passages": 5},
    "reranked": {"method": "rerank", "max_searches": 1, "passages": 5},
    "wide": {"method": "rerank", "max_searches": 1, "passages": 20},
    "agentic": {"method": "rerank", "max_searches": 4, "passages": 5},
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["tune", "test"])
    parser.add_argument("--system", action="append", choices=list(SYSTEMS))
    parser.add_argument("--shard", default="0/1")
    parser.add_argument("--out", default="answers.jsonl")
    args = parser.parse_args()
    part, parts = map(int, args.shard.split("/"))
    lib = library()
    agent = Agent(lib, LLM(lib.settings), lib.settings)
    with open(args.out, "w") as out:
        for q in questions(args.split)[part::parts]:
            for system in args.system or SYSTEMS:
                a = agent.ask(q["question"], ["musique"], **SYSTEMS[system])
                row = {
                    "id": q["id"],
                    "system": system,
                    "status": a.status,
                    "answer": a.text,
                    "reason": a.reason,
                    "quoted": [x.passage.source for x in a.quotes],
                    "shown": list(dict.fromkeys(h.passage.source for s in a.steps for h in s.found)),
                    "steps": [
                        {"search": s.search, "action": s.action, "proposed": s.proposed, "reasoning": s.reasoning}
                        for s in a.steps
                    ],
                    "calls": a.usage.calls,
                    "tokens_in": a.usage.tokens_in,
                    "tokens_out": a.usage.tokens_out,
                    "seconds": round(a.seconds, 1),
                }
                print(system, q["id"], a.status, repr(a.text), "|", q["answers"][0], q["answerable"], flush=True)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
