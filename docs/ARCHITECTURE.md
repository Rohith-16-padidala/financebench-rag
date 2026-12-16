# Architecture

How the system is put together and why. For setup, see [OPERATIONS.md](OPERATIONS.md). For test results, see [EVALUATION.md](EVALUATION.md).

## 1. Purpose and scope

Answer questions about a single company's 10-K filing and show which pages the answer came from.

**In scope:** one filing per question, three search modes, cited answers, a web UI.
**Out of scope:** questions across several filings, scanned or image-only PDFs, tables that need OCR, user accounts, production hosting.

## 2. System overview

```
                 INDEXING (once per filing)
 PDF ──► pages (cache/<doc>/pages/page_NNN.txt)
     ──► token chunks ──► nomic embeddings ──► Chroma (chroma_db/)

                 ANSWERING (every question)
 question ──► search (vector | bm25 | hybrid) ──► top-k chunks
          ──► build context (size-limited) ──► Groq LLM ──► answer + sources
```

Two entry points share one module: the Streamlit app (`app.py`) and the notebooks both call `rag_core.ask()`. There is a single implementation of the pipeline.

## 3. Components

| Component | File / location | Responsibility |
|---|---|---|
| Page cache | `cache/<doc>/` | Stores the PDF and one text file per page. A `complete.txt` marker means extraction finished. |
| Chunker | `rag_core.chunk_by_tokens` | Splits each page at the embedding model's token limit, with overlap. Never crosses a page boundary. |
| Embedder | `rag_core.get_model` | Loads `nomic-embed-text-v1.5` once per process. |
| Vector store | `chroma_db/`, collection `nomic_pages` | Persistent Chroma with cosine distance. Metadata: `doc_name`, `page`. |
| Retriever | `rag_core.search` | Vector, BM25 or hybrid ranking for one filing. |
| Context builder | `rag_core.build_context` | Adds chunks, best first, until `MAX_CONTEXT_CHARS`. |
| Generator | `rag_core.generate` | Calls Groq with a strict "use only the context and cite pages" prompt. |
| UI | `app.py` | Filing picker, search mode, chunk count, answer, and source pages. |

## 4. Data flow in detail

### 4.1 Indexing

1. `load_pages` reads the page text files from the cache.
2. `chunk_by_tokens` tokenizes each page and cuts windows of `max_seq_length - HEADROOM` tokens with `OVERLAP` tokens shared between neighbours. Pages under 50 characters are skipped. Most filing pages fit in one chunk, so a table stays with its title.
3. Each chunk is embedded as `search_document: <filing title> | <first 120 chars>\n<text>`. The header gives the model context. The stored document is the plain text without the header.
4. Vectors are normalized and upserted into Chroma with id `<doc>_<n>`.
5. Indexing is idempotent. If any chunk exists for the filing, it returns immediately.

### 4.2 Retrieval

All searches are restricted to one filing (`where doc_name = ...`).

| Mode | How it ranks |
|---|---|
| `vector` | Embeds the question as `search_query: <question>` and ranks by cosine similarity. |
| `bm25` | Scores chunk text with BM25 over lowercase alphanumeric tokens. Built per query from the stored chunks. |
| `hybrid` | Merges the two full rankings with reciprocal rank fusion: score = sum of `1 / (60 + rank)`. |

### 4.3 Generation

The top-k chunks are formatted as `[page N]` blocks and sent to the LLM with temperature 0. The system prompt tells it to use only the context, cite pages, show calculations, and say it cannot find the answer when the context lacks it.

## 5. Configuration

All in the settings block of `rag_core.py`.

| Setting | Value | Meaning |
|---|---|---|
| `EMBED_MODEL` | `nomic-ai/nomic-embed-text-v1.5` | Reads up to 8192 tokens. |
| `LLM_MODEL` | `openai/gpt-oss-20b` | Served by Groq. |
| `COLLECTION` | `nomic_pages` | Chroma collection name. |
| `HEADROOM` | 100 | Tokens reserved for prefix, header and special tokens. |
| `OVERLAP` | 100 | Tokens shared by neighbouring chunks. |
| `MAX_CONTEXT_CHARS` | 20000 | Cap on text sent to the LLM. |

Secrets: `GROQ_API_KEY`, read from `.env`.

## 6. Known limitations and trade-offs

- **Retrieval quality.** The correct page reaches the top 5 for a minority to about half of questions, depending on setup. See [EVALUATION.md](EVALUATION.md).
- **Context cap.** Because the cap is in characters, large pages can mean fewer chunks than requested.
- **BM25 is rebuilt on every query.** It reads every chunk of the filing. It is fine for a few hundred chunks, and wasteful at scale.
- **No section awareness yet.** A filter that searches only the relevant statement was the best improvement in earlier tests, but it is not in this pipeline.
- **PDF text quality.** Extraction sometimes splits words ("Balance Shee t"), which hurts keyword matching.
- **Single process.** The embedding model and Chroma client run in the same process as the app.

## 7. Possible evolution

1. Add the section filter and measure it.
2. Add a reranker over the top candidates.
3. Cache the BM25 index per filing.
4. Support multi-filing questions.
5. Add answer-level evaluation with an LLM judge.
