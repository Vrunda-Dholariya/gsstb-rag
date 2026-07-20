# Architecture Overview

This document explains how the system is built and, more importantly, **why** each
decision was made.

---

## 1. Pipeline

### Indexing (run once, `build_index.py`)

```
data/pdfs/*.pdf
      │
      ▼  src/ingest.py
  load_pdf()      read each PDF page by page, decode glyph-encoded text
      │           attach metadata: {source, standard, subject, page}
      ▼
  chunk_pages()   split each page into ~1000-char chunks with 200-char overlap
      │           (chunking happens WITHIN a page, never across pages)
      ▼  src/vectorstore.py
  build_index()   embed every chunk with all-MiniLM-L6-v2
      │           store text + embedding + metadata in ChromaDB
      ▼
  chroma_db/      4,177 chunks, persisted to disk
```

### Answering (per user message)

```
user question + chat history
      │
      ▼  src/generator.py :: condense_question()
  standalone query        follow-ups like "explain it more simply" are rewritten
      │                   into self-contained questions before retrieval
      ▼  src/retriever.py :: hybrid_search()
  ┌────────────────┬────────────────┐
  │ semantic search│ BM25 keyword   │   run in parallel over the same corpus
  │ (ChromaDB)     │ search         │
  └────────┬───────┴───────┬────────┘
           └── RRF fusion ──┘            merge two ranked lists by rank, not score
                    │
                    ▼  top 5 chunks (text + source + page)
           format_context()               label each chunk with its book and page
                    │
                    ▼  Groq llama-3.3-70b-versatile, temperature 0.1
           grounded answer + citations    or an explicit refusal
```

---

## 2. Design decisions

### 2.1 `pypdf` over PyMuPDF, and glyph decoding

The GSSTB PDFs embed fonts **without a Unicode character map**. Naive extraction returns
raw glyph names instead of characters:

```
/G101/G114/G97/G98/G108/G101   instead of   "erable"
```

I tested both libraries:

| Library | Output | Recoverable? |
|---|---|---|
| PyMuPDF | control characters (`␦ ! " #`) | ❌ information destroyed |
| `pypdf` | `/G101/G114/…` | ✅ the glyph codes are preserved |

`pypdf`'s output *looked* worse but **retained the information** — each `/G101` still
carries the character code `101`. `decode_glyphs()` converts these back with `chr()`,
recovering the text exactly. This is why `pypdf` was chosen despite PyMuPDF generally
being the stronger parser: **preserving recoverable data beats a cleaner-looking failure.**

The decoder is a no-op on well-formed PDFs, so it is safe to apply to every document.

### 2.2 Chunking within page boundaries

Chunks are created **per page**, never spanning two pages.

The alternative — concatenating the whole book and then chunking — produces chunks that
straddle a page break, which makes the citation ambiguous: if a chunk contains text from
pages 46 and 47, which page should be cited? Any answer would sometimes be wrong.

By chunking inside each page, **every chunk maps to exactly one page**, so citations are
correct by construction rather than by estimation. Citation accuracy was an explicit
requirement, so this constraint was chosen deliberately over marginally better chunk
coherence.

### 2.3 Chunk size 1000 / overlap 200

Page-sized chunks bury the relevant sentence among unrelated text, weakening retrieval.
~1000 characters is small enough to be topically focused and large enough to contain a
complete explanation.

The 200-character overlap (20%) prevents a definition being split across a boundary. A
chunk containing only half a definition matches poorly against a question about it, so
without overlap some answers present in the corpus become unretrievable.

### 2.4 `all-MiniLM-L6-v2` embeddings

Small (~90 MB), fast on CPU, runs locally with no API cost or rate limit, and offers a
strong quality-to-size ratio for semantic similarity. Since the corpus is fixed and
modest (4,177 chunks), a larger embedding model would add latency and memory cost without
a proportionate retrieval gain.

### 2.5 ChromaDB as the vector store

Chosen because it stores **metadata alongside vectors** and supports filtering on it
natively. That single property serves three requirements at once:

- citations (`source`, `page` travel with every retrieved chunk)
- automatic textbook routing (metadata reveals which book an answer came from)
- optional query filtering by `standard` / `subject`

It also persists to disk, so the ~6-minute embedding step runs only once.

### 2.6 Hybrid search with Reciprocal Rank Fusion

Embeddings match **meaning** but blur **exact tokens** — formulas, proper nouns and
technical terms. BM25 does the opposite. Running both and merging covers each method's
blind spot.

The two produce incompatible scores (cosine distance vs. BM25 relevance), so they cannot
simply be added. **Reciprocal Rank Fusion** avoids this by using only *rank*:

```
points(chunk) = Σ  1 / (k + rank_in_that_list)        k = 60
```

A chunk retrieved by both methods accumulates points twice and rises to the top — so
agreement between two independent methods becomes the ranking signal, with no score
normalisation required.

**Two bugs found and fixed during tuning:**

1. Whitespace tokenization left punctuation attached (`photosynthesis,`), so BM25 never
   matched key terms. Fixed with regex tokenization.
2. Queries matched on stopwords (`what`, `is`, `in`), letting irrelevant chunks score
   above zero and dilute the fused results. Fixed by removing stopwords from queries and
   discarding zero-score matches, so keyword search returns *nothing* rather than noise.

On the query *"What is Photosynthesis, and can you explain it in detail?"*, top-5 keyword
precision improved from **0/5 to 5/5**, and hybrid from **3/5 to 5/5**.

### 2.7 Grounding and refusal

Refusal is enforced primarily by the **system prompt**, not by a distance threshold.

I measured retrieval distances for in-corpus vs. out-of-corpus questions: a valid question
scored ~0.65 and an unanswerable one ~0.80. That gap is too narrow to threshold reliably —
it would either reject valid hard questions or admit bad ones.

Instead the model receives *only* the retrieved chunks and is instructed to answer solely
from them, replying with a fixed sentence when the answer is absent. The vector store
always returns its top-k, even for nonsense queries, so **the grounding instruction — not
the retriever — is what makes refusal reliable.**

`temperature=0.1` keeps generation faithful to the source rather than creative.

Citations are constrained to sources *actually used*, not merely retrieved; an earlier
version listed every retrieved source, which produced technically-inaccurate citations.

### 2.8 Follow-up handling by query condensing

*"Explain it more simply"* contains no searchable content — embedding it retrieves noise.
Before retrieval, the question and recent history are sent to the LLM (at
`temperature=0.0`) to be rewritten into a standalone question. Only the last 3 exchanges
are used, to bound cost and avoid stale context.

The rewritten query is surfaced in the UI so the behaviour is transparent to the user.

### 2.9 No LangChain (deliberate)

The pipeline is implemented directly rather than through an orchestration framework.
LangChain would have shortened the code but hidden retrieval, prompting and fusion behind
abstractions. For a system whose core requirements are *citation accuracy* and *refusal
behaviour*, being able to inspect and tune each step directly was worth the extra code —
and it means every design decision here is one I can explain and defend.

---

## 3. Testing approach

Correctness is measured, not assumed. `evaluate.py` runs a 23-question set (18 answerable
across all six books, 5 verified absent) and reports retrieval hit rate, refusal accuracy,
false refusal rate, and citation validity.

Citation validity is checked by regex-extracting citations from the generated answer and
asserting they are a subset of the chunks actually retrieved — detecting hallucinated
page numbers automatically.

The metric functions are themselves unit-tested (`eval/test_metrics.py`) against
deliberately broken inputs, confirming each can return `False`. A metric that cannot fail
cannot validate anything.

---

## 4. Known limitations

- **Scanned PDFs are unsupported.** Text-layer extraction only; image-only pages yield no
  text and are skipped. OCR would be required.
- **Fixed-size chunking** ignores document structure; splitting on headings or paragraphs
  would likely improve coherence.
- **No reranking.** A cross-encoder over the fused candidates would likely improve
  precision further.
- **Evaluation set is small and self-authored**, so results are indicative, not exhaustive.
- **Diagrams and tables in the textbooks are not captured** — only linear text is indexed.
