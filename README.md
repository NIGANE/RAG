*This project has been created as part of the 42 curriculum by amerkht.*

# RAG against the machine ( knowledge-augmented-gen )

## Description

This project is a Retrieval-Augmented Generation (RAG) system that answers questions about a codebase/documentation set. Given a question, the system retrieves the most relevant passages from the knowledge base and uses them to produce an answer grounded in the source material.

**Goal:** build a complete pipeline (indexing, retrieval, answering) and evaluate how well it finds the right source for each question.

**Overview:**
- Documents are split into chunks and indexed with BM25.
- For each question, the top-k chunks are retrieved.
- Retrieval quality is measured with recall@k against a ground-truth dataset.

## Instructions

### Requirements
- Python <version>
- Dependencies listed in `pyproject.toml`

### Installation
```bash
make install
```

### Execution
```bash
uv run python3 -m src index [--hybrid | --vector] [--max_chunk_size <int>]
uv run python3 -m src search <query> [--k <int>]
uv run python3 -m src search_dataset --dataset_path <path> --save_directory <dir> [--k <int>]
uv run python3 -m src answer <query> [--k <int>] [--model <str>]
uv run python3 -m src answer_dataset --student_search_results_path <path> --save_directory <dir> [--model <str>]
uv run python3 -m src evaluate –student_search_results_path <path> –dataset_path <path>
```

## System architecture


1. **Ingestion:** reads the source files from `/data/raw`.
2. **Chunking:** splits each file into chunks, keeping `file_path`, `first_character_index` and `last_character_index` for every chunk.
3. **Indexing:** tokenizes chunks and builds the BM25 index, saved to `/data/process`.
4. **Retrieval:** tokenizes the query with the same function, scores all chunks, returns the top-k as `MinimalSource` objects.
5. **Answer generation:** passes the retrieved chunks and the question to `Qwen/Qwen3-0.6B` (default).
6. **Evaluation:** compares retrieved chunks against the dataset to compute recall@k.

```
documents -> chunker -> tokenizer -> BM25 index
                                         |
question -> tokenizer -> retriever -> top-k chunks -> LLM -> answer
                                         |
                                     recall@k
```

## Chunking strategy

Documents are split into chunks of at most **2000 characters**, using a strategy chosen by file type. Supported files are `.py`, `.md`, `.mdx`, `.rst` and `.txt`; empty or unreadable files are skipped.

### Strategy by file type

| File type | Strategy |
|---|---|
| `.py` | Parsed with Python's `ast` module. Each top-level function, async function and class becomes one chunk, so code is never cut in the middle of a definition. |
| `.md`, `.mdx`, `.rst`, `.txt` | Split on Markdown headings (`#` to `######`). Each section becomes one chunk, and text before the first heading is chunked separately. |
| Fallback | Fixed-size "blind" chunking (see below). |

### Handling oversized or unstructured content

- A function, class or section longer than the limit is passed to the **blind chunker**.
- Code outside definitions (imports, constants, module-level code) is chunked separately so no text is lost.
- If a Python file has a syntax error or no function or class, or a text file has no headings, the whole file goes to the blind chunker.
- The **blind chunker** packs whole lines into a chunk until adding the next line would exceed the limit. A single line longer than the limit is cut into fixed-size pieces. There is no overlap between chunks.

### Metadata

Each chunk keeps its `file_path`, `first_character_index` and `last_character_index` (a character range in the original file), together with its text. This is what lets retrieved chunks be compared against the ground-truth sources when computing recall@k.

### Incremental processing

Chunks are serialized to `data/process/chunks.pkl` together with each file's modification time and the chunk size used. On the next run, only new or modified files are re-chunked, unchanged files reuse their stored chunks, and everything is rebuilt if the chunk size changed.

### Why this approach

Splitting along the structure of the content (functions, classes, headings) keeps each chunk about one topic, which helps BM25 rank the right passage. The size cap prevents very large chunks from diluting scores, and it keeps chunks small enough to fall inside a ground-truth span. The cost is that very short sections and definitions become very small chunks.

## Retrieval method

- **Algorithm:** BM25 `Indexer.search`.
- **Tokenization:** lowercase/casefold, split on non-alphanumeric characters, split camelCase and letter/digit boundaries, keep the compound token as well (e.g. `getUserName` gives `get`, `user`, `name`, `getusername`).
- **Same tokenizer** is used for documents and queries.
- **Ranking:** chunks are scored against the query and sorted by descending score; the top-k are returned.

## Performance analysis

**Metric:** recall@k is the fraction of questions for which at least one of the top-k retrieved chunks overlaps the ground-truth source (same file, overlapping character range). It is computed over all questions that have a ground-truth source.

**Evaluation setup:** `dataset_code_public.json`, 99 questions, all with student results, chunk size 2000 characters, BM25 retrieval.

| k | Questions found | Recall@k |
|---|---|---|
| 1 | 30 / 99 | 30.3% |
| 3 | 49 / 99 | 49.5% |
| 5 | 58 / 99 | 58.6% |
| 10 | 63 / 99 | 63.6% |

### Analysis

- **Recall grows with k, with diminishing returns.** Going from k=1 to k=3 finds 19 more questions, k=3 to k=5 finds 9 more, and k=5 to k=10 only 5 more. Most correct chunks are therefore ranked near the top, but the right chunk is often not first.
- **Ranking is the main weakness at low k.** Only about 30% of questions have a hit at rank 1, so BM25 often finds the right area but places other chunks above it.
- **About 36% of questions (36 / 99) are never found in the top 10.** These are likely retrieval failures rather than ranking failures: the question wording shares few exact terms with the target chunk (vocabulary mismatch), or the relevant chunk is split or too small to score well. <Check a few failing questions and state the real cause here.>

## Design decisions

**BM25 over TF-IDF.** Both rank chunks by how well they match the query's terms, but BM25 fits this project better:
- **Term frequency saturation:** in TF-IDF, a word repeated many times keeps raising the score. BM25 caps this effect, so a chunk is not favored just because it repeats a word.
- **Length normalization:** chunks vary widely in size (a short function vs. a 2000-character section). BM25 adjusts for chunk length with the `b` parameter, while plain TF-IDF tends to favor longer chunks.
- **Tunable:** `k1` and `b` can be adjusted to the dataset, and BM25 needs no embedding model, so it is fast and runs fully locally.


## Challenges faced

### Tokenizer edge cases

BM25 only works well if queries and documents are split into the same tokens, and code is full of identifiers that a simple whitespace split handles badly. The main problems were:

- **camelCase:** `getUserName` should match queries for `get`, `user` or `name`, but also the full identifier. The tokenizer splits at lower-to-upper transitions and also keeps the compound token (`getusername`).
- **Digits:** `abc123` was not split at the letter/digit boundary because the condition that flushes the buffer could never be true (it tested `isalnum()` on the previous character when that character was always alphanumeric). Checking that the previous character is not a digit fixed it, so `abc123` gives `abc`, `123` and `abc123`.
- **Compound deduplication:** the compound token was only added if it was not already in the document's token list. This made its term frequency wrong when an identifier appeared several times, and it was slow on long documents. The compound is now added once per occurrence, based on whether that word produced more than one part.
- **Acronyms:** `HTTPServer` is split into `http` and `server` instead of staying as one token. <Remove this line if not implemented.>
- **Accents and casing:** text is normalized and lowercased/casefolded so `Café` and `cafe` match. <Remove this line if not implemented.>
- **Consistency:** the same function is used to tokenize documents and queries, otherwise tokens would never match.

### Mismatch between the evaluation definition and the metric

My first `recall` function computed `hits / k` for every question: the fraction of the top-k chunks that overlap the ground-truth source. That is actually **precision@k**, not recall. With a single ground-truth source, a perfect retrieval (right chunk at rank 1) scored only `1/k`, and the score could reach 1.0 only if all k chunks overlapped the source.

Recall@k asks a different question: *was the right source found in the top k?* The fix was to count a question as found if **at least one** of the top-k chunks overlaps the ground-truth source, then divide the number of found questions by the number of evaluated questions. A bug where the result variable was never updated (so the function always returned 0) was fixed at the same time, along with a division-by-zero guard when no question qualifies.

## Example usage

```bash
# Build the index
uv run python3 -m src index;

# search with a query
uv run python3 -m src search "What is the return type annotation for the _apply_matches function in vLLM's multimodal rocessing module?" --k 5

```

Example output:
```
Ingestion complete! Indices saved under data/process
data/raw/vllm-0.10.1/tests/multimodal/test_processing.py [0:2000]
data/raw/vllm-0.10.1/tests/entrypoints/test_chat_utils.py [28884:30876]
data/raw/vllm-0.10.1/vllm/v1/engine/core.py [33087:35063]
data/raw/vllm-0.10.1/examples/online_serving/openai_chat_completion_tool_calls_with_reasoning.py [823:2199]
data/raw/vllm-0.10.1/docs/features/tool_calling.md [3183:4098]
```

## Resources

**References**
- BM25 / Okapi BM25: (https://medium.com/@kimdoil1211/bm25-for-developers-a-guide-to-smarter-keyword-search-e6d83e8c8c8c)
- RAG overview: (https://aws.amazon.com/what-is/retrieval-augmented-generation/)
- AST Library documentation: (https://docs.python.org/3/library/ast.html) - (https://realpython.com/ref/stdlib/ast/)


## Use of AI

AI tools were used as an assistance resource throughout the development of this project, particularly for:

- **Design Decisions:** Exploring architectural approaches and evaluating implementation choices.
- **Debugging:** Identifying potential issues, understanding errors, and exploring possible solutions.
- **Optimization:** Reviewing implementation strategies and identifying opportunities to improve code efficiency and maintainability.
- **Documentation:** Assisting in drafting and organizing the structure of this README.

AI-generated suggestions were treated as recommendations rather than final decisions. All proposed solutions were reviewed, evaluated, and adapted where appropriate to ensure they aligned with the project's requirements and the developer's understanding.

## Bonus Features

### 1. Semantic Embeddings (Vector Retrieval)

Implemented semantic retrieval using a lightweight CPU-compatible embedding model (`all-MiniLM-L6-v2`).

The project uses a dedicated `VectorIndexer` class, inheriting from the common `Indexer` base class, to:
- Generate embeddings for document chunks.
- Build and persist a vector index.
- Retrieve relevant chunks based on semantic similarity rather than exact keyword matching.

### 2. Hybrid Retrieval

Implemented hybrid retrieval by combining lexical and semantic retrieval into a unified ranking.

The project provides three indexing strategies through the **Strategy Design Pattern**:

- `LexicalIndexer`: Keyword-based retrieval using BM25.
- `VectorIndexer`: Semantic retrieval using embeddings.
- `HybridIndexer`: Combines lexical and semantic retrieval results.

All three strategies inherit from the common `Indexer` base class, allowing retrieval strategies to be selected and used through a shared interface.

### 3. Incremental Indexing

Implemented a custom incremental indexing algorithm to avoid rebuilding the entire index whenever a document changes.

The algorithm identifies modified files using its last modification timestamp with `os.path.getmtime(file_path)` and processes only the affected documents, reducing unnecessary document processing and indexing operations.

### 4. Caching

Implemented caching using Python's `functools.lru_cache` to reduce repeated computation and improve performance.

Caching is applied to two operations:

- **BM25 Search (`Indexer.search`)**: Caches lexical search results to avoid recomputing scores for repeated queries.
- **LLM Inference (`Agent.inference`)**: Caches generated answers to avoid repeating inference for identical inputs.

### 5. Local HTTP API (Django REST Framework)

The project exposes its RAG functionality through a local HTTP API built with Django REST Framework (DRF).

This allows external applications to interact with the indexing, retrieval, and answer-generation pipelines without relying on the CLI.

Available endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/index/` | Generates document indices. |
| POST | `/search/` | Retrieves relevant document chunks. |
| POST | `/search-dataset/` | Executes retrieval against a dataset. |
| POST | `/answer/` | Retrieves context and generates an answer. |
| POST | `/answer-dataset/` | Generates answers for previously retrieved search results. |

**Start the API:**

```bash
uv run python -m src api
```

The server runs locally at `http://localhost:8080/`.
