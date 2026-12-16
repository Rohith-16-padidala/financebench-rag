# Evaluation

How we measured the system, what we found, and how far to trust it.

## 1. Method

**Data.** 27 questions from [PatronusAI/financebench](https://huggingface.co/datasets/PatronusAI/financebench), covering 5 filings: 3M 2018, Amcor 2023, AMD 2022, American Express 2022 and Boeing 2022. Each question has a gold evidence page from the dataset.

**What is measured.** Retrieval only. The LLM is not called. For each question, the filing is searched and the rank of the first chunk from the gold page is recorded.

**Metrics.**

| Metric | Meaning |
|---|---|
| hit@k | Share of questions whose gold page is in the top k chunks. |
| MRR | Mean of `1 / rank` of the first correct chunk. 1.0 means always first. |

hit@5 is the main number, because the app sends about five chunks to the LLM. MRR is for comparing how high the right page ranks.

**Why page-level.** A question is a hit if any chunk from the gold page appears, so setups with different chunk sizes can be compared.

## 2. Results

### 2.1 Embedding and filtering experiments (hit@5)

| Setup | hit@5 |
|---|---|
| MiniLM, 1000-character chunks | 41% |
| MiniLM + section filter | 56% |
| bge-base + chunk headers | 52% |
| bge-base + headers + section filter | 56% |

The section filter searches only the statement a question refers to (for example the cash flow statement).

### 2.2 Search modes with nomic, whole-page chunks

| Mode | hit@1 | hit@3 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|
| vector | 7% | 22% | 33% | 56% | 0.21 |
| bm25 | 7% | 11% | 15% | 30% | 0.13 |
| hybrid | 19% | 26% | 30% | 37% | 0.26 |

### 2.3 Chunk size (nomic, counts out of 27)

| Chunk tokens | Chunks | Mode | hit@1 | hit@3 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|---|---|
| 256 | 3022 | vector | 4 | 9 | 11 | 12 | 0.26 |
| 256 | 3022 | bm25 | 3 | 3 | 3 | 5 | 0.14 |
| 256 | 3022 | hybrid | 4 | 6 | 9 | 10 | 0.23 |
| 512 | 1634 | vector | 3 | 7 | 9 | 15 | 0.23 |
| 512 | 1634 | bm25 | 3 | 3 | 4 | 5 | 0.15 |
| 512 | 1634 | hybrid | 2 | 8 | 8 | 10 | 0.21 |
| whole page (8092) | 884 | vector | 2 | 6 | 9 | 15 | 0.21 |
| whole page (8092) | 884 | bm25 | 2 | 3 | 4 | 8 | 0.13 |
| whole page (8092) | 884 | hybrid | 5 | 7 | 8 | 10 | 0.26 |

### 2.4 A single question, 3M FY2018 capital expenditure (gold page 59)

| Setup | Rank of page 59 |
|---|---|
| MiniLM vector | 137 |
| MiniLM BM25 | 546 |
| MiniLM hybrid | 265 |
| nomic vector | 4 |
| bge-base with headers | 2 |
| bge-base with headers + section filter | 1 |

### 2.5 End-to-end spot checks

Through the web app, the 3M question returned $1,577 million with vector, BM25 and hybrid search. An Amcor quick-ratio question returned "cannot find", because its gold page was not retrieved.

## 3. Findings

1. **Retrieval limits quality.** Correct answers followed correct retrieval. Failures were mostly retrieval misses, and the model said so instead of guessing.
2. **BM25 underperforms on filings.** Financial reports repeat the same terms on many pages.
3. **Section filtering gave the largest gain** in the tests where it was used.
4. **Chunk size has no clear winner.** 256-token vector search is best at hit@5 (11 vs 9), but whole pages and 512 tokens are better at hit@10 (15 vs 12). The gap is two questions.
5. **Filings differ.** American Express was the weakest, with 0 of 7 in the top 5 using vector search.

## 4. Validity and limitations

- **Small sample.** 27 questions. A difference of one or two questions is within noise, so these results show direction, not proof.
- **Mixed experiments.** The numbers in 2.1, 2.2 and 2.3 come from different runs, models and settings. Compare within a table, not across tables.
- **Chunk counts.** In 2.3, top-k counts chunks, so small chunks can fill the top 5 with several chunks from one page.
- **No answer-level scores.** Retrieval only. An LLM-judge run was started and stopped, so no answer accuracy is reported.
- **No held-out set.** The same 27 questions guided our choices, so results may be optimistic.

## 5. How to reproduce

Open `rag_pipeline.ipynb` and run, in order:

1. The pipeline cells (settings through `ask()`) and index the filings.
2. **Retrieval evaluation** for hit@k and MRR.
3. **Check what each search retrieves** for the rank of the gold page by method.
4. **Chunk size comparison** for section 2.3 (runs in memory and does not touch your database).

## 6. Recommended next evaluations

- Add more questions per filing, and a held-out set.
- Measure the section filter and a reranker inside the nomic pipeline.
- Add an LLM-judge for answer correctness and faithfulness to the cited pages.
- Report results per filing, not only overall.
