# Decision records

Short records of the main design choices, in the usual format: context, decision, consequences. Add a new record when a decision changes.

## ADR-001: Cache extracted pages on disk

**Status:** accepted
**Context:** Reading a PDF is slow, and every experiment needs the page text.
**Decision:** Extract each PDF once into `cache/<doc>/pages/page_NNN.txt`, with a `complete.txt` marker when finished.
**Consequences:** Experiments start fast and pages stay inspectable. A partly downloaded filing (no marker) is ignored, but must be deleted or finished by hand.

## ADR-002: Chunk by tokens, one page at a time

**Status:** accepted
**Context:** Embedding limits are in tokens. Characters misjudge them, and a chunk that spans two pages loses the page number.
**Decision:** Split each page by the embedding model's token limit minus headroom, with overlap. Keep the page number in metadata.
**Consequences:** Every chunk maps to one page, so page-level evaluation and citations are exact. Most pages become one chunk.

## ADR-003: Use nomic-embed-text-v1.5

**Status:** accepted, with caveats
**Context:** Filing pages are long, and tables lose meaning when cut.
**Decision:** Use a model with an 8192-token window, with `search_document:` and `search_query:` prefixes.
**Consequences:** Whole pages fit. In tests it was not clearly better than smaller models on the original 3M question, and the model is larger (about 550 MB). The choice rests on convenience, not on measured gain.

## ADR-004: Offer vector, BM25 and hybrid search

**Status:** accepted
**Context:** Questions with names or numbers favour keyword search, and paraphrased questions favour embeddings.
**Decision:** Support all three, merged with reciprocal rank fusion (k = 60), selectable in the app.
**Consequences:** Users and tests can compare modes. Measured results favour vector or hybrid, and BM25 alone was weak.

## ADR-005: Evaluate retrieval before answers

**Status:** accepted
**Context:** Wrong answers can come from search or from the LLM, and they look the same.
**Decision:** Measure whether the gold page is retrieved (hit@k, MRR) before judging generated answers.
**Consequences:** Cheap, repeatable, and no API calls. It doesn't show whether the answer is correct. That needs a judge step.

## ADR-006: Groq with a strict grounding prompt

**Status:** accepted
**Context:** Financial answers must not invent numbers, and the project must use open models and a free tier.
**Decision:** Use `openai/gpt-oss-20b` on Groq at temperature 0. The prompt requires the context only, page citations, and "cannot find" when the answer is missing.
**Consequences:** The system declines instead of guessing. The free tier limits tokens per request, so context is capped by `MAX_CONTEXT_CHARS`.

## ADR-007: Notebooks are append-only

**Status:** accepted
**Context:** The learning notebook records the whole path, including failed experiments.
**Decision:** Add cells to `rag.ipynb`. Never overwrite or edit existing cells. The clean pipeline lives in `rag_pipeline.ipynb` and `rag_core.py`.
**Consequences:** The history is complete but long. Use `rag_pipeline.ipynb` for the current design.

## ADR-008: Section filter not yet in the main pipeline

**Status:** open
**Context:** The section filter gave the largest gain in earlier tests (41% to 56% hit@5).
**Decision:** Not added to `rag_core.py` yet. First measure it on the nomic setup.
**Consequences:** The app does not benefit from the best known improvement until this is done.
