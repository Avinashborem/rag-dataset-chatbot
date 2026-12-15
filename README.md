# 🎓 RAG Dataset Chatbot

**Live demo:** https://rag-datasetchatbot.streamlit.app

A Retrieval-Augmented Generation (RAG) chatbot that answers questions **strictly from a supplied dataset** (a college FAQ).
If the dataset does not contain the answer, it says so instead of guessing.

Built with **Python · Pandas · Sentence Transformers · FAISS · Groq (open-weight GPT-OSS) / Ollama · Streamlit**.

## Features

| Assignment requirement | How it is implemented |
|---|---|
| Load & clean dataset | `src/data_loader.py` - CSV/JSON/JSONL via Pandas; whitespace normalised, empty rows, rows missing an answer and duplicates removed, with a cleaning report shown in the UI |
| Prepare documents | Each row becomes a `Field: value` text block; long rows are chunked with overlap |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2` default; BGE-small and MPNet selectable), L2-normalised |
| Vector index | FAISS `IndexFlatIP` (inner product on normalised vectors = cosine similarity), cached on disk |
| Retrieve top-k | Hybrid search: `(1-α)·cosine + α·BM25`, returns top-k records with scores |
| Generate answer | Only the retrieved records + the question are sent to the LLM (Groq or Ollama) |
| Grounding | System prompt contains the required rule and exact refusal sentence, temperature 0, **plus** a hard similarity guardrail |
| Streamlit UI | Streaming chat, source viewer with scores, citations, dataset inspector, "how it works" tab |
| Testing | 15-question test set + automatic scoring + generated test report |

**Bonus features included:** retrieved rows & similarity scores · `[S#]` source citations · conversation history with
follow-up question rewriting · upload-your-own CSV/JSON dataset · multiple LLM options (3 Groq models + 2 Ollama) ·
multiple embedding models · evaluation page comparing retrieval accuracy and answer quality · conversation download.

## Architecture

```
User question
   │  (follow-up? → rewritten into a standalone question using chat history)
   ▼
Sentence-Transformers embedding ──► FAISS cosine search  ┐
                                                         ├─► hybrid ranking ─► top-k records
Query tokens ────────────────────► BM25 keyword search   ┘
   ▼
Relevance guardrail:  best cosine < threshold ?  ── yes ──► "I could not find this information in the provided dataset."
   │ no                                                       (LLM is never called)
   ▼
Grounded prompt (context only + strict rules) ──► LLM (Groq / Ollama) ──► answer with [S1][S2] citations ──► Streamlit UI
```

### Why two layers against hallucination?
1. **Retrieval guardrail** - if nothing in the dataset is similar to the question (e.g. *"Who won the cricket world cup?"*),
   the bot refuses *without calling the LLM at all*, so the model cannot answer from its general knowledge.
2. **Prompt guardrail** - when context *is* retrieved, the prompt forces the model to use only that context and to output the
   exact refusal sentence if the answer is missing. Temperature is 0.

### Why hybrid retrieval is available but off by default
Embeddings capture meaning (*"live on campus"* ≈ *"hostel"*), BM25 catches exact terms (names, numbers, codes), and the app
can blend them with the sidebar's keyword-weight slider. On this dataset, however, the evaluation showed that keyword
scores hurt heavily reworded questions, so the final default is **pure semantic search (α = 0)** - see *Retrieval tuning* below.

## Project structure

```
rag-dataset-chatbot/
├── app.py                    # Streamlit chat UI
├── pages/1_Evaluation.py     # Evaluation dashboard (retrieval + answer quality)
├── src/
│   ├── config.py             # settings, model catalogues, refusal sentence
│   ├── data_loader.py        # load / clean / convert rows to documents
│   ├── vector_store.py       # embeddings, FAISS index, hybrid search
│   ├── prompts.py            # grounding prompts
│   ├── llm.py                # Groq + Ollama clients (streaming)
│   ├── rag_pipeline.py       # end-to-end pipeline + guardrail
│   ├── evaluation.py         # scoring logic
│   └── shared.py             # cached resources + sidebar
├── data/college_faq.csv      # source dataset
├── eval/
│   ├── test_questions.json   # 15 test questions with expected answers
│   ├── run_eval.py           # CLI that generates the test report
│   └── test_report.md        # generated test report (deliverable #6)
├── tests/test_pipeline.py    # offline unit tests (no API key needed)
├── screenshots/              # UI screenshots
├── requirements.txt
└── .env.example
```

## Setup & run

**Prerequisites:** Python 3.10+ and a free [Groq API key](https://console.groq.com/keys).

```bash
# 1. Clone and enter the project
git clone https://github.com/<your-username>/rag-dataset-chatbot.git
cd rag-dataset-chatbot

# 2. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux

# 3. Install dependencies (first run downloads the embedding model, ~90 MB)
pip install -r requirements.txt

# 4. Add your API key
copy .env.example .env            # Windows   (macOS/Linux: cp .env.example .env)
#   then edit .env and set GROQ_API_KEY=...

# 5. Launch the app
streamlit run app.py
```

Open http://localhost:8501. No Groq key? Install [Ollama](https://ollama.com), run `ollama pull llama3.2`, and pick
**Ollama** in the sidebar - everything then runs locally.

### Run the tests & generate the test report

```bash
pytest -q                 # offline unit tests (cleaning, retrieval, guardrail, prompt rule)
python -m eval.run_eval   # runs 15 questions against the real pipeline -> eval/test_report.md
```

## Dataset

`data/college_faq.csv` - 62 rows of a fictional university FAQ (admissions, fees, hostel, placements, exams, campus life).
It deliberately contains **2 duplicate rows, 1 blank row and 1 row with a missing answer**, so the cleaning step is demonstrable:
62 rows → 58 clean, indexed records. You can also upload any CSV/JSON in the sidebar.

## Testing summary

See [`eval/test_report.md`](eval/test_report.md) for the full table (question, expected answer, actual answer, grounded?).
The 15 questions cover five **factual**, five **paraphrased** (different wording from the dataset) and five
**out-of-dataset** questions, including tricky ones: a plausible-but-absent program (Aerospace), an absent fact
(mobile app) and a future-dated fee.

## Design decisions & limitations

- **Cosine threshold is per embedding model** (BGE scores higher overall than MiniLM); it is adjustable in the sidebar.
- `IndexFlatIP` is exact search - ideal for FAQ-sized data. For millions of rows, swap in `IndexHNSWFlat` or `IndexIVFFlat`.
- If FAISS cannot be loaded (e.g. a locked-down Windows PC), the app automatically falls back to an exact NumPy cosine search that returns the same results; the sidebar shows which backend is active.
- Answers are scored automatically by keyword match + refusal detection; it is a strong signal, not a substitute for reading the report.
- The LLM can occasionally cite a wrong `[S#]` tag; the full retrieved context is always shown so answers can be verified.

## Screenshots

| Grounded answer with sources | Out-of-dataset refusal |
|---|---|
| ![answer](screenshots/01_grounded_answer.png) | ![refusal](screenshots/02_refusal.png) |

| Evaluation page | Dataset cleaning |
|---|---|
| ![eval](screenshots/03_evaluation.png) | ![data](screenshots/04_dataset.png) |

## Retrieval tuning (what the evaluation showed)

The 15-question test set was run with different settings (`python -m eval.run_eval --alpha ... --embedding ...`):

| Setting | Overall accuracy | Retrieval hit-rate | MRR | Refusal accuracy |
|---|---|---|---|---|
| MiniLM, hybrid α=0.3 (initial) | 80.0% | 70% | 0.700 | 100% |
| BGE-small, hybrid α=0.3 | 80.0% | 70% | 0.700 | 100% |
| MPNet, hybrid α=0.3 | 73.3% | 70% | 0.700 | 80% |
| MiniLM, hybrid α=0.1 | 100% | 100% | 0.858 | 100% |
| **MiniLM, pure semantic α=0** (final default) | **100%** | **100%** | **0.933** | **100%** |

**Finding:** three different embedding models failed the same three heavily reworded questions, so the
embedding model was not the problem. The keyword (BM25) component was. Its score is normalised so the best
keyword match always gets 1.0, which outweighs small differences in cosine similarity and pulls in records
that share a word like "exams" or "room" but not the meaning. Lowering the keyword weight fixed all three.

**Caveat:** the setting was tuned on this 15-question set, which is small, so the 100% should be read as
"works well on this dataset", not as a general guarantee. Hybrid search remains available through the sidebar slider.

## Running in GitHub Codespaces (no local install needed)

Useful on computers that block PyTorch/FAISS (this project was verified this way).

1. On the repo page click **Code → Codespaces → Create codespace on main**, and open it in the browser or in VS Code.
2. In the codespace terminal:
   ```bash
   pip install -r requirements.txt
   echo "GROQ_API_KEY=your_key_here" > .env
   python -m pytest -q
   python -m eval.run_eval
   bash start.sh   # shortcut for: python -m streamlit run app.py --server.headless true --server.address 0.0.0.0
   ```
3. Open the **Ports** tab (next to Terminal), find port **8501**, and click the **globe icon** to open the app.
   Do not use the `localhost` / `Network URL` / `External URL` printed in the terminal - those are internal to the cloud machine.
4. If the page is empty, check the app is still running: `curl -s -o /dev/null -w "%{http_code}\n" http://localhost:8501` should print `200`.

> **Tip:** the repo includes a `.devcontainer/` config, so a new codespace installs the requirements and forwards
> port 8501 automatically, and `start.sh` is a shortcut for the run command. Instead of creating `.env`, you can store
> your key as a Codespaces secret named `GROQ_API_KEY` (GitHub → Settings → Codespaces → Secrets).
