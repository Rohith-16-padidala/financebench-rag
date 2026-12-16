# Filing Q&A: a RAG project I built to learn how RAG really works

![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License](https://img.shields.io/badge/license-MIT-green) ![Tests](https://img.shields.io/badge/tests-pytest-informational)

Ask a question about a company's annual report (a 10-K), and get an answer with the page it came from.

> "What is the FY2018 capital expenditure for 3M?" → *$1,577 million (page 59)*

This started as a learning project. I wanted to understand RAG from a business and job-market point of view, so I built it step by step, tested every idea, and kept the results, including the ideas that didn't work.

---

## What it does

1. **Reads** 10-K filings from the [FinanceBench](https://huggingface.co/datasets/PatronusAI/financebench) dataset, one page at a time.
2. **Cuts** each page into chunks and turns them into embeddings with `nomic-embed-text-v1.5`.
3. **Stores** them in a local Chroma database.
4. **Finds** the pages that match your question using vector, keyword (BM25) or hybrid search.
5. **Asks** an LLM on Groq to answer using only those pages, and to cite the page number.

If the answer isn't in the pages it found, it says so instead of guessing.

```
INDEXING (once per filing)
  PDF -> pages (cache/) -> token chunks -> nomic embeddings -> Chroma

ANSWERING (every question)
  question -> search (vector / BM25 / hybrid) -> top pages -> Groq LLM -> answer + sources
```

## Quick start

```powershell
git clone https://github.com/Rohith-16-padidala/financebench-rag.git
cd financebench-rag
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # then put your Groq key in .env
streamlit run app.py
```

The app lists the filings found in `cache/`. Build that folder first by running the page-extraction cells in `rag.ipynb`. Details are in the [operations guide](docs/OPERATIONS.md).

## Results at a glance

27 questions across 5 filings. "Hit@5" means the correct page was in the top 5 results.

| Setup | Hit@5 |
|---|---|
| Baseline (MiniLM) | 41% |
| Better embeddings with chunk headers (bge-base) | 52% |
| Searching only the relevant statement (section filter) | **56%** |

The biggest gain came from searching the right section, not from a bigger model. The full numbers, and how far to trust them, are in the [evaluation report](docs/EVALUATION.md).

## Tests

```powershell
pip install pytest
pytest tests
```

The tests are fast. They need no model download, database or API key.

## Documentation

| Doc | Read it for |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | How the system is built, component by component |
| [Evaluation](docs/EVALUATION.md) | How we measured retrieval, full results, and their limits |
| [Decisions](docs/DECISIONS.md) | Why each design choice was made |
| [Operations](docs/OPERATIONS.md) | Setup, adding filings, and troubleshooting |

## What's in the folder

| File | What it is |
|---|---|
| `rag.ipynb` | The learning notebook. Every experiment, in the order I did them. Messy, but honest. |
| `rag_pipeline.ipynb` | The clean version: just the pipeline, plus the retrieval checks and evaluations. |
| `rag_core.py` | The pipeline as plain Python. The notebook and the app both use it. |
| `app.py` | The Streamlit web app. |
| `requirements.txt` | Python packages. |
| `cache/` | Pages extracted from each PDF, so the PDF is only read once. |
| `chroma_db/` | The vector database. |

## Setting it up

You need Python and a free [Groq API key](https://console.groq.com).

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Create a file called `.env` in this folder with one line:

```
GROQ_API_KEY=your_key_here
```

Never paste the key into the notebook or commit it anywhere. Keep it in `.env` only.

In VS Code, select the `venv` kernel for the notebooks, or you'll get errors like `No module named 'dotenv'`.

The first run downloads the embedding model (about 550 MB) and indexes a filing, which is slow on a CPU. After that, it's stored and skipped.

## Running it

**The app**

```powershell
streamlit run app.py
```

Pick a filing, pick a search type, choose how many chunks to use, and ask.

**From Python**

```python
from rag_core import index_filing, ask

index_filing("3M_2018_10K")
result = ask("3M_2018_10K", "What is the FY2018 capital expenditure?", method="hybrid", k=5)
print(result["answer"])
print(result["sources"])
```

## What I learned

I tested on 27 questions across 5 filings. "Hit@5" means the correct page was in the top 5 results.

**1. Retrieval is the real problem, not the LLM.** When the right page reached the model, it answered correctly. When it didn't, the model said it couldn't find it. Fixing search matters more than picking a bigger model.

**2. A lot of my guesses were wrong.**
- BM25 was *worse* than vector search. Financial reports repeat the same words on every page.
- A bigger embedding model (nomic, 8192 tokens) wasn't better than the small one.
- A reranker didn't help when I used the original question.

**3. What did help:**

| Setup | Hit@5 |
|---|---|
| MiniLM baseline | 41% |
| bge-base with chunk headers | 52% |
| MiniLM + section filter | 56% |
| bge-base + headers + section filter | 56% |

The biggest win wasn't a fancier model. It was *searching only the right section* (for example, only the cash flow statement for a cash flow question).

**4. Chunk size didn't matter much.** 256-token, 512-token and whole-page chunks ended up within a couple of questions of each other. With only 27 questions, that gap is noise.

| Chunk size | Best method | Hit@5 | MRR |
|---|---|---|---|
| 256 tokens | vector | 11 / 27 | 0.26 |
| 512 tokens | vector | 9 / 27 | 0.23 |
| whole page | hybrid | 8 / 27 | 0.26 |

(MRR = how high the first correct page ranks. 1.0 is always first.)

**5. Evaluation is the most useful thing here.** Without it, I'd have trusted my hunches.

## Known limits

- The correct page shows up in the top 5 only about half the time at best.
- American Express is the weakest filing: 0 of 7 questions found in the top 5 with vector search.
- The section filter isn't in the `nomic` pipeline yet. I measured it earlier on the MiniLM and bge setups.
- PDF extraction splits some words ("Balance Shee t"), which hurts keyword search.
- The free Groq tier limits how much text I can send, so the app caps the context at 20,000 characters. With big pages, you may get fewer than the chunks you asked for.
- I only evaluated retrieval. I haven't scored the answers with an LLM judge.

## Ideas for next

- Add the section filter to the `nomic` pipeline and measure it.
- Try a reranker inside the full pipeline.
- Write more evaluation questions, so small differences mean something.
- Score the final answers, not just the retrieved pages.

## Stack

Python · sentence-transformers (`nomic-ai/nomic-embed-text-v1.5`) · Chroma · rank_bm25 · Groq (`openai/gpt-oss-20b`) · Streamlit · Jupyter
