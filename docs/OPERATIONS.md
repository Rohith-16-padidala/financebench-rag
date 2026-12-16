# Operations guide

Setup, daily use, and troubleshooting. Written for Windows with PowerShell.

## 1. Requirements

- Python 3.10 or newer
- About 1 GB of free disk space (model download, database, cached pages)
- A free [Groq API key](https://console.groq.com)
- Internet access for the first model download and for every answer (Groq)

## 2. Install

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## 3. Configure

Create `.env` in the project folder:

```
GROQ_API_KEY=your_key_here
```

Rules for the key:
- Keep it in `.env` only. Never type it into a notebook cell or share it in chat or screenshots.
- Pass the variable **name** to `os.getenv("GROQ_API_KEY")`, not the key itself.
- If a key has ever been pasted somewhere public or shared, revoke it in the Groq console and make a new one.

## 4. Run

**Web app**

```powershell
streamlit run app.py
```

Opens at `http://localhost:8501`. Pick a filing, choose a search mode and number of chunks, ask a question. The first question on a new filing indexes it, which takes a while on a CPU.

**Notebooks.** Open `rag_pipeline.ipynb` in VS Code and select the `venv` kernel. Run the cells in order.

## 5. Adding a filing

1. Put the PDF in `cache/<NAME>/`, and extract its pages using the `get_pages` cell in `rag.ipynb`.
2. Confirm `cache/<NAME>/complete.txt` exists.
3. Restart the app. The filing appears in the picker.
4. Index it from the app (first question) or with `index_filing("<NAME>")`.

## 6. Data and storage

| Path | Contents | Safe to delete? |
|---|---|---|
| `cache/` | PDFs and extracted pages | Yes, but you'll need to re-extract. |
| `chroma_db/` | Vector database | Yes. Filings are re-indexed on next use. |
| `.env` | API key | Never commit or share. |
| `eval_results_*.json` | Saved evaluation outputs | Yes. |

To reset one collection:

```python
import chromadb
chromadb.PersistentClient(path="chroma_db").delete_collection("nomic_pages")
```

Close notebooks and the app first, since they hold the database open.

## 7. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError: dotenv` (or other module) | Notebook is using the wrong kernel | Select the `venv` kernel, restart it. |
| "Groq key loaded: False" | `.env` missing, empty, or a key passed to `os.getenv` | Use `GROQ_API_KEY` as the name. Save `.env` with the key on one line. |
| `RuntimeError: GROQ_API_KEY is missing` | The app can't find `.env` | Run from the project folder. |
| Chroma "hnsw segment reader" error | A corrupted collection | Delete the collection (section 6) and re-index. |
| "not indexed yet" | Filing hasn't been indexed | Run `index_filing(name)`. |
| Answers say "cannot find" | The correct page wasn't retrieved | Raise the number of chunks, or try vector instead of BM25. |
| Fewer chunks than requested | `MAX_CONTEXT_CHARS` reached | Raise it, within Groq's rate limits. |
| Groq rate-limit or token errors | Free-tier limits | Lower chunks or the context cap, or wait and retry. |
| Notebook edits vanish after saving | VS Code saved a stale copy while the file changed on disk | Use **File: Revert File**, then edit. |
| `ConnectionResetError` in the Streamlit log on Windows | Harmless asyncio noise | Ignore. |
| Slow first run | Model download and CPU embedding | One time only. Later runs skip stored filings. |

## 8. Security and privacy notes

- Questions and retrieved filing text are sent to Groq. Don't use confidential documents unless that is acceptable for you.
- Filings in this project are public 10-K documents.
- `.env` and `chroma_db/` should not be committed or shared.
