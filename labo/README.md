*This project has been created as part of the 42 curriculum by amerkht.*

# RAG against the machine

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

- **Algorithm:** BM25 (`<library or own implementation>`), parameters `k1=<..>`, `b=<..>`.
- **Tokenization:** lowercase/casefold, split on non-alphanumeric characters, split camelCase and letter/digit boundaries, keep the compound token as well (e.g. `getUserName` gives `get`, `user`, `name`, `getusername`).
- **Same tokenizer** is used for documents and queries.
- **Ranking:** chunks are scored against the query and sorted by descending score; the top-k are returned.

## Performance analysis

**Metric:** recall@k = the fraction of questions for which at least one of the top-k retrieved chunks overlaps the ground-truth source (same file, overlapping character range).

| k | recall@k |
|---|----------|
| 1 | `<value>` |
| 3 | `<value>` |
| 5 | `<value>` |
| 10 | `<value>` |

Discuss:
- How recall changes with k and why.
- Which questions fail and why (tokenization, chunk size, vocabulary mismatch).
- Speed: indexing time and time per query.

## Design decisions

- Why BM25 (simple, no embeddings needed, strong on exact identifiers in code).
- Why this chunk size and overlap.
- Why this tokenizer (camelCase and digit splitting, compound token kept).
- How a "hit" is defined (overlap with the ground-truth span).
- Any caching or persistence choices.

## Challenges faced

Document real problems and how you solved them, for example:
- Tokenizer edge cases (camelCase, acronyms, digits, accents) and how they were fixed.
- Chunks larger than the ground-truth span causing missed hits.
- Mismatch between evaluation definition and metric (recall vs precision).
- Performance on a large corpus.

## Example usage

```bash
# Build the index
<command>

# Ask a question
<command> "How does <feature> work?"

# Evaluate
<command> --k 5
```

Example output:
```
<paste a real output here>
```

## Resources

**References**
- BM25 / Okapi BM25: <link to an article or paper>
- RAG overview: <link>
- Information retrieval evaluation (recall@k): <link>
- Library documentation: <link>

**Use of AI**

AI (<tool name>) was used for:
- Reviewing and debugging the tokenizer used for BM25 preparation.
- Reviewing the recall@k evaluation function and clarifying the difference between recall and precision.
- Drafting the structure of this README.

All AI-suggested code was read, tested and understood by the authors before being included. <Adjust this list to match what you actually did.>
