# 📚 GSSTB Textbook Q&A — Conversational RAG System

A conversational AI assistant that answers questions **strictly from Gujarat State
School Textbook Board (GSSTB) textbooks**, with exact **source and page citations** —
and which **honestly refuses** when the answer is not in the books.

**🔗 Live demo:** _(add your deployed link here)_

### Grounded answer with page citations
![Answer](docs/01-answer-with-sources1.png)

### The exact source passages the answer was based on
![Source passages](docs/01-answer-with-sources2.png)

### Automatic cross-textbook routing — one answer drawing on two books
![Cross-textbook](docs/02-cross-textbook.png)

### Conversational follow-up — the rewritten standalone query is shown
![Follow-up](docs/03-follow-up.png)

### Honest refusal — the system does not invent an answer
![Honest refusal](docs/04-honest-refusal.png)

### Evaluation results
![Evaluation](docs/05-evaluation.png)

---

## What it does

- Indexes multiple textbook PDFs (Std 9–12, multiple subjects) into a searchable knowledge base
- Answers questions in a single chat interface, **only** from textbook content
- Automatically works out which textbook(s) are relevant — no manual selection
- Cites the **textbook name and page number** for every answer, plus the exact passages used
- Says *"I could not find this information in the provided textbooks"* rather than inventing an answer
- Handles follow-up questions (*"explain it more simply"*) by rewriting them into standalone queries

## Knowledge base

Six textbooks from https://gsstb.gujarat.gov.in/Home/gsstb/Std9to12 — **4,177 indexed chunks**:

| Textbook | Standard | Subject |
|---|---|---|
| `Std9_Science.pdf` | 9 | Science |
| `Std10_Maths.pdf` | 10 | Mathematics |
| `Std11_PhysicsPart1.pdf` | 11 | Physics (Part 1) |
| `Std11_PhysicsPart2.pdf` | 11 | Physics (Part 2) |
| `Std12_ChemistryPart1.pdf` | 12 | Chemistry (Part 1) |
| `Std12_ChemistryPart2.pdf` | 12 | Chemistry (Part 2) |

---

## Setup

**Requirements:** Python 3.10+ and a free [Groq API key](https://console.groq.com/keys).

```bash
# 1. Clone and enter the project
git clone <your-repo-url>
cd gsstb-rag

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add your API key
#    Create a file named .env in the project root containing:
#    GROQ_API_KEY=gsk_your_key_here

# 4. Build the search index (one-time, ~6 minutes)
python build_index.py

# 5. Run the app
streamlit run app.py
```

Open http://localhost:8501.

> **Note (Windows):** if `streamlit` is not on your PATH, use `py -m streamlit run app.py`.

---

## Try it yourself

**Answerable — watch the citations:**
- `What is photosynthesis?` → Std 9 Science
- `What is a quadratic equation?` → Std 10 Maths
- `What is Newton's second law of motion?` → Std 11 Physics
- `What are haloalkanes?` → Std 12 Chemistry

**Cross-textbook routing (answers from more than one book):**
- `State the universal law of gravitation.` → Std 9 Science **+** Std 11 Physics

**Honest refusal — the system will not invent an answer:**
- `What is Ohm's Law?` — plausible, but genuinely absent from these six books
- `Who won the FIFA World Cup in 2022?`

**Conversational follow-up:**
1. `What is photosynthesis?`
2. `Explain it more simply` → the rewritten query is shown as *🔎 Searched for: …*

---

## How it works

```
PDFs ─► extract text per page ─► chunk within page boundaries ─► embed ─► ChromaDB
                                                                              │
question ─► condense follow-ups ─► hybrid search (semantic + BM25, fused) ─────┘
                                          │
                                          ▼
                          grounded answer + page citations
```

Full details and reasoning: **[ARCHITECTURE.md](ARCHITECTURE.md)**

| Layer | Choice |
|---|---|
| PDF parsing | `pypdf` (page-level, with glyph decoding) |
| Chunking | Custom, 1000 chars / 200 overlap, within page boundaries |
| Embeddings | `sentence-transformers` — `all-MiniLM-L6-v2` |
| Vector store | ChromaDB (persistent, cosine similarity) |
| Keyword search | BM25 (`rank-bm25`) |
| Fusion | Reciprocal Rank Fusion |
| LLM | Groq — `llama-3.3-70b-versatile` |
| UI | Streamlit chat |

---

## Evaluation

I built a 23-question evaluation set (`eval/questions.json`) spanning all six textbooks,
including **5 questions deliberately not answerable** from the corpus (verified absent by
scanning the indexed chunks).

| Metric | Result |
|---|---|
| Retrieval hit rate (correct textbook retrieved) | **18/18 (100%)** |
| Correct refusals on unanswerable questions | **5/5 (100%)** |
| False refusals on answerable questions | **0/18 (0%)** |
| Valid citations (no hallucinated pages) | **23/23 (100%)** |

Citation validity is verified programmatically: citations are regex-extracted from the
answer and checked against the metadata of the chunks actually retrieved, so an invented
page number is detected rather than trusted.

```bash
python evaluate.py          # run the evaluation, writes eval/results.json
python -m eval.test_metrics # unit-test the metrics themselves (13 cases)
```

The metric functions are themselves unit-tested with deliberately good *and* broken inputs
(including hallucinated page numbers), to confirm each metric can actually **fail** —
a metric that cannot return `False` cannot validate anything.

**Limitations:** the evaluation set is small and hand-authored, so these numbers are
indicative rather than exhaustive. Multi-hop questions and answers spanning several pages
are not yet covered.

---

## Project structure

```
gsstb-rag/
├── app.py                  # Streamlit chat interface
├── build_index.py          # One-time: PDFs -> embeddings -> ChromaDB
├── evaluate.py             # Evaluation harness + metrics
├── requirements.txt
├── src/
│   ├── ingest.py           # PDF loading, glyph decoding, chunking
│   ├── vectorstore.py      # Embeddings + ChromaDB
│   ├── retriever.py        # Semantic + BM25 + RRF hybrid search
│   └── generator.py        # Query condensing + grounded answer generation
├── eval/
│   ├── questions.json      # 23-question test set
│   ├── test_metrics.py     # Unit tests for the metrics
│   └── results.json        # Generated by evaluate.py
└── data/pdfs/              # Source textbooks
```

---

## Features implemented

**Required**
- ✅ Multiple textbook PDFs as the knowledge base
- ✅ Searchable RAG pipeline
- ✅ Single conversational chat interface
- ✅ Automatic determination of relevant textbook(s)
- ✅ Answers strictly grounded in textbook content
- ✅ Explicit refusal when information is unavailable
- ✅ Source textbook name + page number(s) with every answer
- ✅ Relevant text snippets shown per answer
- ✅ Conversational context across multiple questions

**Bonus**
- ✅ Hybrid search (semantic + keyword, fused with RRF)
- ✅ Streaming responses
- ✅ Metadata filtering by standard/subject (`search(..., standard=, subject=)`)
- ✅ Evaluation suite with metrics

---

## Possible next steps

- Reranking retrieved chunks with a cross-encoder before generation
- OCR fallback for scanned/image-only PDFs
- Persisted session history and user accounts
- Docker packaging for one-command setup
- Larger, independently-authored evaluation set

---

Built by **Vrunda Dholariya** for the Kwiqwork AI/ML Engineer assignment.
