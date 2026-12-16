# %% Settings | **What:** every tunable value in one place.
# **Why:** you change one line to run an experiment.
import os
import re
from pathlib import Path

import chromadb
from dotenv import load_dotenv
from groq import Groq
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "nomic-ai/nomic-embed-text-v1.5"   # reads up to 8192 tokens
LLM_MODEL = "openai/gpt-oss-20b"                 # served by Groq
COLLECTION = "nomic_pages"
HEADROOM = 100              # tokens kept free for the prefix, header and special tokens
OVERLAP = 100               # tokens shared by neighbouring chunks
MAX_CONTEXT_CHARS = 20000   # limit on text sent to the LLM (free-tier rate limits)

# %% Load the embedding model | **What:** loads `nomic-embed-text-v1.5` once and reuses it.
# **Why:** it can read 8192 tokens, so a whole filing page fits without being cut off.
# The first run downloads about 550 MB.
_model = None

def get_model():
    global _model
    if _model is None:
        try:
            _model = SentenceTransformer(EMBED_MODEL)
        except (ValueError, OSError, ImportError):
            # older library versions need the model's own code from Hugging Face
            _model = SentenceTransformer(EMBED_MODEL, trust_remote_code=True)
    return _model

# %% Read pages from the cache | **What:** reads the page text files saved by `get_pages`.
# **Why:** extraction already happened, so we don't open the PDF again.
def list_filings():
    return sorted(f.parent.name for f in Path("cache").glob("*/complete.txt"))

def load_pages(doc_name):
    files = sorted(Path("cache", doc_name, "pages").glob("page_*.txt"))
    return [{"page": int(f.stem.split("_")[1]), "text": f.read_text(encoding="utf-8")}
            for f in files]

# %% Chunk by tokens | **What:** cuts each page at the embedding model's token limit.
# **Why:** limits are in tokens, not characters. Since filing pages are far below 8192 tokens,
# **each page normally becomes one chunk**, so a table stays together with its title.
def chunk_by_tokens(pages, size=None, overlap=OVERLAP):
    model = get_model()
    size = size or model.max_seq_length - HEADROOM
    chunks = []
    for p in pages:
        text = p["text"].strip()
        if len(text) < 50:
            continue
        spans = model.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                                verbose=False)["offset_mapping"]
        for start in range(0, len(spans), size - overlap):
            window = spans[start:start + size]
            chunks.append({"page": p["page"], "tokens": len(window),
                           "text": text[window[0][0]:window[-1][1]]})
            if start + size >= len(spans):
                break
    return chunks

# %% Index into Chroma | **What:** embeds every chunk and saves it, once per filing.
# **Why:** embedding is the slow step. Each chunk gets a header (filing and page heading),
# and nomic expects the prefix `search_document:` on stored text.
def get_collection():
    client = chromadb.PersistentClient(path="chroma_db")
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

def index_filing(doc_name):
    collection = get_collection()
    if collection.get(where={"doc_name": doc_name}, limit=1)["ids"]:
        return 0                                  # already indexed
    chunks = chunk_by_tokens(load_pages(doc_name))
    title = doc_name.replace("_", " ")
    to_embed = []
    for c in chunks:
        heading = " ".join(c["text"].replace("Table of Contents", "").split())[:120]
        to_embed.append(f"search_document: {title} | {heading}\n{c['text']}")
    vectors = get_model().encode(to_embed, batch_size=4, normalize_embeddings=True,
                                 show_progress_bar=True)
    collection.upsert(
        ids=[f"{doc_name}_{i}" for i in range(len(chunks))],
        documents=[c["text"] for c in chunks],
        embeddings=vectors.tolist(),
        metadatas=[{"doc_name": doc_name, "page": c["page"]} for c in chunks],
    )
    return len(chunks)

# %% Three kinds of search | **Vector** matches meaning. **BM25** matches words.
# **Hybrid** merges both rankings (reciprocal rank fusion), so a chunk that ranks well in
# either list can rise. All three search one filing only.
def _all_chunks(doc_name):
    data = get_collection().get(where={"doc_name": doc_name}, include=["documents", "metadatas"])
    return {i: {"page": m["page"], "text": d}
            for i, d, m in zip(data["ids"], data["documents"], data["metadatas"])}

def _tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def vector_ids(doc_name, question, n):
    q = get_model().encode(f"search_query: {question}", normalize_embeddings=True)
    res = get_collection().query(query_embeddings=[q.tolist()], n_results=n,
                                 where={"doc_name": doc_name})
    return res["ids"][0]

def bm25_ids(chunks, question, n):
    ids = list(chunks)
    bm25 = BM25Okapi([_tokenize(chunks[i]["text"]) for i in ids])
    scores = bm25.get_scores(_tokenize(question))
    return [ids[i] for i in sorted(range(len(ids)), key=lambda i: -scores[i])[:n]]

def search(doc_name, question, method="hybrid", k=5):
    chunks = _all_chunks(doc_name)
    if not chunks:
        raise ValueError(f"{doc_name} is not indexed yet")
    rankings = []
    if method in ("vector", "hybrid"):
        rankings.append(vector_ids(doc_name, question, len(chunks)))
    if method in ("bm25", "hybrid"):
        rankings.append(bm25_ids(chunks, question, len(chunks)))
    scores = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking, 1):
            scores[i] = scores.get(i, 0) + 1 / (60 + rank)
    return [chunks[i] for i in sorted(scores, key=lambda i: -scores[i])[:k]]

# %% Generate the answer with Groq | **What:** sends the question and retrieved pages to the LLM.
# **Why:** the prompt tells it to use only those pages, cite them, and admit when the answer
# isn't there. That is what limits made-up numbers.
def build_context(chunks):
    parts, used, size = [], [], 0
    for c in chunks:                               # best first; stop at the size limit
        part = f"[page {c['page']}]\n{c['text']}"
        if parts and size + len(part) > MAX_CONTEXT_CHARS:
            break
        parts.append(part[:MAX_CONTEXT_CHARS])
        used.append(c)
        size += len(part)
    return "\n\n".join(parts), used

def generate(question, context):
    load_dotenv()
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY is missing from .env")
    response = Groq(api_key=key, max_retries=5).chat.completions.create(
        model=LLM_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content":
                "You are a financial filings assistant. Answer using ONLY the context. "
                "Cite pages like [page 12]. Show any calculation. If the context does not "
                "contain the answer, say you cannot find it."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    )
    return response.choices[0].message.content

# %% End to end | **What:** `ask()` is the whole RAG: search, build context, generate.
# The notebook and the web app both use this.
def ask(doc_name, question, method="hybrid", k=5):
    context, used = build_context(search(doc_name, question, method, k))
    return {"answer": generate(question, context), "sources": used}
