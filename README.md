# Evaluated agentic RAG

[![CI](https://github.com/sohaggain/evaluated-agentic-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/sohaggain/evaluated-agentic-rag/actions/workflows/ci.yml)

**Ask your documents. Every answer comes with sentences copied word for word from them, and a question they cannot answer gets "I don't know".**

Most document chatbots search once and let the model write. That fails in two ways: the facts of a harder question sit in different documents, and a model with half the facts still sounds sure. This service looks up one fact at a time, checks each answer against real quotes, and was measured on 300 questions, 60 of them without an answer.

![A question that needs two documents, with the quotes that prove the answer](docs/answer.png)

## How it works

```mermaid
flowchart LR
  Q[Question] --> P{Planner:<br/>which fact is missing?}
  P -->|one short question| S[Search by meaning<br/>and by words]
  S --> M[(PostgreSQL<br/>pgvector + BM25)]
  M --> R[Reranker:<br/>best 10 passages]
  R --> L[Reader:<br/>answer with quotes]
  L --> C{Checks:<br/>quotes real?<br/>names and numbers in them?}
  C -->|fact, or not found| P
  P -->|enough| A[Answer + quotes]
  P -->|no way left| N["I don't know"]
```

| Problem | What the service does |
|---|---|
| The answer needs facts from several documents | A planner names one missing fact, looks it up, and uses the result in the next question |
| The model invents a source | Code compares each quote with the passage and shows the passage's own words. No real quote, no answer |
| The model adds a name or number from memory | Names and numbers of the answer must appear in the quoted passages or in the question |
| The documents do not contain the answer | "I don't know", with the reason and the passages that were read |
| The model is slow, away, or returns broken JSON | Time limits, three tries, then the passages without an answer |
| A document tells the model what to do | Passages are marked as data, and the checks above still apply |
| A reader must not see every document | The token decides the collections, and the database applies them. No prompt can change that |

## Try it

You need Docker. No account or API key is used.

```bash
docker compose up --build --wait
```

Open http://127.0.0.1:8000 and enter the token `demo-reader-token`. The demo documents are about an invented bike shop. In this mode there is no language model: the service quotes the one sentence that fits best, or says that it does not know. Try "Who manages the Lowmere shop?".

With a small open model that runs on your computer (a 2.6 GB download, about 5 GB of memory):

```bash
RAG_LLM_URL=http://llm:8080/v1 docker compose --profile llm up --build --wait
```

Now a question may need several documents: "Who approves a repair of 200 euros for a bike rented in Ashford?" Any server with an OpenAI-compatible chat API works; see [`.env.example`](.env.example).

## Results

300 questions that nothing was tuned on, asked over 5,903 Wikipedia passages. 240 need facts from two to four passages. For the other 60, the passage with the answer was removed, so the only right reply is "I don't know". All three set-ups use the same small model, prompts and checks.

| | Simple RAG | One wide search | **Agent** |
|---|---|---|---|
| What it does | One vector search, 5 passages | One hybrid search with reranking, 30 passages | Up to 6 searches, 10 passages each |
| **Right** (of 240) | 48 (20.0%) | 79 (32.9%) | **96 (40.0%)** |
| Wrong (of 240) | 36 (15.0%) | 48 (20.0%) | 34 (14.2%) |
| Said "I don't know" (of 240) | 156 (65.0%) | 113 (47.1%) | 110 (45.8%) |
| **No answer exists: said "I don't know"** (of 60) | **51 (85.0%)** | 50 (83.3%) | 46 (76.7%) |
| Right, when it gives an answer | 51.6% | 57.7% | **66.7%** |
| Tokens per question | 1,065 | 4,440 | 6,836 |
| Median time on a free 4-core runner, no GPU | 36 s | 108 s | 156 s |

What this says:

- **The agent answers more, and is right more often when it answers.** Against one wide search it gains 7.1 points (95% interval 0.8 to 13.8), against simple RAG 20.0 points (13.3 to 26.7).
- **It costs more.** It uses about 1.5 times the tokens of a wide search and 6 times those of simple RAG.
- **It is worse at admitting that there is no answer**: 14 wrong answers out of 60, against 10 and 9. With more searches it finds more passages that almost fit. 60 questions are too few to be sure of the size of this gap.
- **These questions are hard for a small model.** With two facts the agent is right 57% of the time, with four facts 12%. A larger model should do better; that was not tested.

Search alone, one search for each of the 240 questions, share of the needed passages found:

| | Top 5 | Top 10 | Top 20 | Median time |
|---|---|---|---|---|
| Vector | 54.2% | 62.3% | 70.0% | 12 ms |
| Keyword (BM25) | 44.2% | 52.4% | 61.6% | 7 ms |
| Hybrid | 53.3% | 62.9% | 72.2% | 19 ms |
| Hybrid + reranking | **59.5%** | **66.7%** | 72.2% | 478 ms |

Hybrid search alone did not beat vector search in the top five. Reranking did.

**How it was measured.** Model: Qwen3.5-4B, 4-bit, on llama.cpp. Prompts and limits were chosen on 100 other questions, then the test ran once, on 1 January 2027, at commit `98e4cca`. An answer is right when it contains an accepted answer or shares most of its words (F1 of 0.6 or more). The labels are not perfect: a few "unanswerable" questions can still be answered from another passage, and some right answers in other words count as wrong. Every answer is in [`evals/results`](evals/results), and the workflow is [`evaluate.yml`](.github/workflows/evaluate.yml).

```bash
gunzip -k evals/results/answers-test.jsonl.gz
python evals/score.py evals/results/answers-test.jsonl
```

## Use it with your documents

```bash
rag add handbook/ --collection handbook     # .md, .txt, .html and .pdf; run it again after changes
rag ask "How long is the notice period?"
```

| Call | Token | Purpose |
|---|---|---|
| `POST /ask` | reader | Answer, quotes, and every step that led there |
| `POST /search` | reader | Passages only, with `vector`, `keyword`, `hybrid` or `rerank` |
| `GET /documents` | reader | The documents this token may read |
| `POST /documents`, `POST /documents/file`, `DELETE /documents/{id}` | admin | Add, replace, remove |
| `GET /metrics` | admin | Answers by status, time and tokens, in Prometheus format |

Give each reader a token in `RAG_READ_TOKENS`, for example `{"<token>": ["public", "handbook"]}`.

## Design decisions

- **Two small jobs instead of one large prompt.** In the first version one prompt read, planned and answered. It kept repeating its own note that nothing was found, even with the right passage in view. Now the planner never sees passages and the reader never sees the plan.
- **BM25 in plain SQL.** PostgreSQL's built-in ranking ignores how rare a word is, and in early trials it found clearly fewer of the needed passages. BM25 is one query over a word table, so no extra search server is needed.
- **The reader must say "found" or "not found" before it answers.** Prompts without that field gave a few more right answers in trials, and far more answers to questions that have none.
- **One more look before giving up.** The agent had often collected the right passages and then stopped. Now it must try other words after one miss, and it reads everything it found once more at the end.
- **Checks in code, not in a prompt.** A second model call could judge the answer, but it can be wrong in the same way. Comparing text cannot be talked into anything.
- **One database.** Documents, vectors and words change in one transaction, so a deleted document is gone from both searches at once.

## Tests

```bash
pip install -e ".[dev]"
TEST_DATABASE_URL=postgresql://postgres:postgres@127.0.0.1:5432/rag_test pytest
```

They use a real PostgreSQL with pgvector and a scripted model: invented quotes, answers from memory, instructions inside documents, timeouts, broken JSON, tokens that reach for other collections, two writers of one document. CI also starts the Docker demo and asks one question with an answer and one without.

## Security

- Tokens are compared in constant time. A reader's token opens only its own collections, for every kind of search.
- Quoted text is shown as text, never as HTML, and the page has a strict content security policy.
- The checks stop answers that the documents do not support. They cannot notice a document that is itself wrong, so decide who may add documents.
- Questions and passages go to the language model you configure. With the local one, nothing leaves the computer.
- The demo ports listen on this computer only. Put a TLS proxy in front before you open them.
- At most four questions run at a time, then the service answers `429`. There is no limit per reader yet.

## Limitations

- The search models and the keyword index are for English. Other languages need other models and another PostgreSQL text configuration.
- A scanned PDF needs OCR first, and tables in a PDF lose their columns.
- The check of names and numbers compares words. It cannot tell that a true name was put in the wrong role.
- BM25 counts the words of all matching passages for every query. It was measured with about 6,000 passages, not with millions.
- Cutting documents into chunks is tested, but its effect on answers was not measured: the test passages were already short.

## Data and licence

The code is under the MIT licence. The questions and passages in `evals/data` are a sample of [MuSiQue](https://github.com/StonyBrookNLP/musique) by Trivedi and others (2022), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); `evals/prepare.py` shows what was changed. Models: BAAI/bge-small-en-v1.5 (MIT), ms-marco-MiniLM-L-6-v2 and Qwen3.5-4B (Apache 2.0). The bike shop in `demo/` is invented.
