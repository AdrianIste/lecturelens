# LectureLens: Timestamp-Grounded Question Answering over Video Lectures

[![CI](https://github.com/AdrianIste/lecturelens/actions/workflows/ci.yml/badge.svg)](https://github.com/AdrianIste/lecturelens/actions/workflows/ci.yml)

<p align="center">
  <img src="docs/demo.gif" alt="LectureLens interface" width="900">
</p>

## Abstract

LectureLens is a retrieval-augmented generation (RAG) system that answers questions about a video lecture course and grounds each answer in the exact moments of the videos where the relevant content is presented. The corpus is Yale's ECON 159 *Game Theory* course (Ben Polak, 24 lectures, about 28 hours of speech). Lectures are transcribed with Whisper, segmented into one-minute chunks, embedded with bge-m3 and indexed in PostgreSQL with pgvector. At query time, the 20 nearest chunks are reranked with a cross-encoder, and the five best are passed to a Mistral model instructed to answer only from them, citing each statement as `[Lecture N, M:SS]`.

The system is evaluated on a hand-checked set of 69 questions with time-span annotations. A cross-encoder reranker improves hit@5 from 0.73 to 0.81, and bge-m3 embeddings raise it to 0.84. End to end, 94% of answers are judged correct and 95% faithful to the retrieved passages, with all citations pointing to retrieved passages. A reimplementation with LangChain reproduces the retrieval results exactly.

## 1. System

### 1.1 Indexing

The 24 lectures are downloaded with their official transcripts and YouTube identifiers, transcribed with Whisper (14.1% word error rate against the official transcripts), split into 1,646 chunks of about 60 seconds that keep their timestamps, embedded with bge-m3 (1,024 dimensions), and stored in PostgreSQL with pgvector.

### 1.2 Retrieval

The question is embedded with the same model, and the 20 chunks with the highest cosine similarity are retrieved with an exact pgvector search. A cross-encoder (bge-reranker-base) then scores each question–chunk pair jointly, and the five highest-scoring chunks are kept.

### 1.3 Generation

The five passages are sent to `mistral-small-2603` (temperature 0.2), each enclosed in a tag carrying its citation. The system prompt requires the model to base every statement on the passages, to cite each statement with the citation of its passage, and to state explicitly when the lectures do not cover the question. Each citation is linked to the YouTube video at the corresponding time.

```mermaid
flowchart LR
    subgraph Indexing
        A[Lecture audio] --> B[Whisper] --> C[Timestamped segments] --> D[60 s chunks] --> E[bge-m3] --> F[(PostgreSQL + pgvector)]
    end
    subgraph Answering
        Q[Question] --> G[bge-m3] --> H[Top 20 by cosine similarity]
        F --> H
        H --> I[bge-reranker-base] --> J[Top 5 passages] --> K[Mistral] --> L[Cited answer and video links]
    end
```

### 1.4 Deployment

The system is exposed through a FastAPI service (`POST /ask`), which loads the models once at startup and returns the answer, its sources and the token usage, and through a Streamlit interface that acts as a client of this service. The database, the API and the interface run as three Docker Compose services.

## 2. Evaluation methodology

### 2.1 Question set

The evaluation set contains 69 questions: 63 about the course content (definitions, explanations, examples, and questions whose answer spans several passages) and 6 out-of-scope questions. Questions were drafted by an LLM from the course chapters, then reviewed, corrected and completed manually. 

### 2.2 Retrieval metrics

A retrieved chunk is considered relevant if it belongs to the same lecture as an annotated span and overlaps it in time. Retrieval is measured with hit@k (the proportion of questions with at least one relevant chunk among the top k) and the mean reciprocal rank (MRR).

### 2.3 End-to-end metrics

Answers are graded by an LLM judge (Mistral, temperature 0, structured JSON output) on three binary criteria: correctness with respect to a reference answer, faithfulness to the retrieved passages, and refusal. The judge was validated against manual grading on 15 answers selected to over-represent difficult cases; it disagreed on 5 of 30 decisions, mostly due to errors in the manual grading, and was found slightly lenient on faithfulness. Citations are additionally checked automatically against the retrieved passages.

### 2.4 Statistical uncertainty

With 63 in-scope questions, the 95% confidence interval of a proportion is about ±11 points for hit@5 and ±7 points for correctness. Differences smaller than these margins are not interpreted as improvements. Repeated runs of the same configuration also vary by 2 to 3 points on generation metrics, due to sampling.

## 3. Results

### 3.1 Retrieval

Each configuration changes one component with respect to the previous adopted one. All configurations after the first use the cross-encoder reranker.

| Configuration | hit@1 | hit@5 | hit@20 | MRR | Adopted |
|---|---|---|---|---|---|
| Baseline: bge-small, 60 s chunks, no reranking | 0.37 | 0.73 | 0.89 | 0.52 | |
| Cross-encoder reranking of the top 20 | 0.46 | 0.81 | 0.89 | 0.59 | yes |
| Hybrid retrieval (BM25 and RRF) | 0.46 | 0.79 | 0.90 | 0.58 | no |
| 30 s chunks | 0.37 | 0.62 | 0.79 | 0.48 | no |
| 60 s chunks with 15 s overlap | 0.38 | 0.70 | 0.83 | 0.50 | no |
| 90 s chunks | 0.44 | 0.78 | 0.94 | 0.59 | no |
| bge-base embeddings | 0.46 | 0.83 | 0.90 | 0.59 | no |
| bge-m3 embeddings | 0.44 | 0.84 | 0.92 | 0.58 | yes |

### 3.2 End-to-end answers

| Metric | Baseline | Final system |
|---|---|---|
| Correct | 0.92 | 0.94 |
| Faithful | 0.98 | 0.95 |
| Wrongly refused (in scope) | 0.08 | 0.03 |
| Valid citations | 1.00 | 1.00 |
| Refused (out of scope) | 0.83 | 0.83 |

### 3.3 Comparison with a LangChain implementation

The retrieval and generation stages were reimplemented with LangChain (HuggingFaceEmbeddings, PGVector, a cross-encoder reranker within a ContextualCompressionRetriever, and a prompt, chat model and output parser chain), using the same models and parameters. Retrieval metrics are identical (hit@5 0.84, hit@20 0.92, MRR 0.58), the same questions are missed, and the same sources are returned for a given question.

## 4. Discussion

**Reranking.** The gap between hit@5 and hit@20 of the baseline indicated that relevant chunks were often retrieved but ranked too low. Joint encoding of the question and the passage by a cross-encoder closes some of this gap.

**Lexical retrieval.** BM25 fused with dense retrieval through reciprocal rank fusion did not improve recall. The questions are mostly conceptual and paraphrase the lecture, and spoken transcripts contain fillers and recognition errors (for example "Cornell" for "Cournot"), which limits the value of exact term matching.

**Chunk size.** Shorter chunks split explanations, overlapping chunks fill the candidate list with near-duplicates, and longer chunks perform worse at equal context length (hit@3 of 0.68 for 90 s chunks against hit@5 of 0.81 for 60 s chunks).

**Effect of retrieval on answers.** Retrieval improvements translate into small end-to-end gains, mostly fewer unjustified refusals. Answer correctness was already high with the baseline retrieval.

**Frameworks.** The LangChain implementation is considerably shorter for retrieval, but hides the query embedding and the database queries.

## 5. Limitations

- Faithfulness is 0.95: the model occasionally adds information that is not present in the passages.
- One of the six out-of-scope questions is answered instead of being refused.
- The evaluation set is small, so confidence intervals are wide, and part of the annotations is aligned with the 60 s chunking.
- The reranker is primarily English; questions in other languages would require a multilingual reranker.

## 6. Reproducibility

### Requirements

Linux or WSL2, an NVIDIA GPU with 8 GB of memory, [uv](https://docs.astral.sh/uv/), Docker with GPU support, and a [Mistral API key](https://console.mistral.ai/).

### Installation

```bash
git clone https://github.com/AdrianIste/lecturelens.git
cd lecturelens
make install
cp .env.example .env   # set the database password and MISTRAL_API_KEY
```

### Building the index

```bash
make download     # lectures, official transcripts and metadata
make transcribe   # Whisper transcription on the GPU
make chunks       # 60 s chunks
make db-up        # PostgreSQL with pgvector in Docker
make index        # embedding and storage of the chunks
```

### Querying

```bash
make ask Q="Why is it hard for firms to sustain a collusive agreement?"
make up           # database, API (http://localhost:8000/docs) and interface (http://localhost:8501)
make down
```

```bash
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" -d '{"question": "What is a dominated strategy?"}'
```

### Evaluation

```bash
make eval-asr                  # transcription word error rate
make eval-retrieval-rerank     # retrieval of the final system
make eval-retrieval-langchain  # LangChain retrieval (after make langchain-index)
make eval-generation           # end-to-end evaluation with the LLM judge
make check                     # linting and unit tests
```

The complete experiment log is in `reports/experiments.md`, and the evaluation reports are in `reports/`.

### Repository structure

```text
src/lecturelens/
├── download.py, transcribe.py, chunking.py     # corpus construction
├── embeddings.py, db.py, indexing.py           # embedding and storage
├── search.py, reranking.py                     # retrieval (bm25.py, hybrid.py: hybrid retrieval experiment)
├── generation.py, citations.py                 # prompting, generation and citations
├── evaluate_retrieval.py, evaluate_generation.py, validate_judge.py, evaluate_asr.py
├── api.py, app.py                              # FastAPI service and Streamlit interface
└── langchain_rag.py                            # LangChain implementation
eval/questions.json                             # evaluation set
reports/                                        # evaluation reports and experiment log
```

## Acknowledgements

The lectures are from Ben Polak, *Game Theory* (ECON 159), [Open Yale Courses](https://oyc.yale.edu/), distributed under a Creative Commons BY-NC-SA license. The system relies on Whisper large-v3-turbo through faster-whisper, BAAI bge-m3 and bge-reranker-base, and the Mistral API.

The code of this repository is released under the MIT License. The course material remains under its original license.