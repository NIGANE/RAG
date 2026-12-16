from collections import defaultdict
from pathlib import Path
from tqdm import tqdm
import numpy as np
from src.indexer import Indexer
from src.chunker import Chunker
from typing import List, Dict, Tuple, Any, cast
from src.datatype import BM25Index, RagQuestion, SearchResults, ChunkResuls
from sentence_transformers import SentenceTransformer
from src.models import (MinimalSource,
                        StudentSearchResults, MinimalSearchResults)
import uuid
from src.error import DataValidation, UsageError
from pydantic import ValidationError


class HybridIndexer(Indexer):
    """Implement hybrid retrieval by combining lexical and vector search."""
    def __init__(self, dest: str = 'data/process',
                 llm: str = "all-MiniLM-L6-v2") -> None:
        """Initialize the hybrid indexer and its sentence embedding model.

        Args:
            dest: Directory containing processed chunks and index files.
            llm: Sentence Transformer model identifier used to generate
            embeddings.
        """
        super().__init__(dest)
        self.model: SentenceTransformer = SentenceTransformer(llm)

    def tokenize_chunks(self) -> Path:
        """Generate lexical and vector indices from processed document chunks.

        Loads serialized chunks, generates embeddings, calculates BM25
        statistics, and saves the resulting hybrid index. Skips indexing if a
        valid vector index already exists.

        Returns:
            Path: Path to the generated index file, or an empty path if no
            chunks are available.
        """
        if (self.index_file_founded(vector=True)):
            return self.dest / self.res_file_name

        try:
            loads: Any = Chunker.load(str(self.dest / Chunker.exported_format))
            obj: ChunkResuls = ChunkResuls.model_validate(loads)
            self.chunks = obj.chunks
        except ValidationError as e:
            raise DataValidation(e)

        data: List[str] = []
        if (not self.chunks):
            return Path('')
        with tqdm(
                self.chunks, desc="Tokenizing",
                unit=" chunks", total=len(self.chunks) + 5) as group:
            for chunk in group:
                self.tokens.append(self.split(chunk[1]))
                data.append(chunk[1])
        embedding: np.ndarray | None = self.vectorize(data)
        self.t_freq: List[Dict[str, int]] = self.term_frequency(self.tokens)
        self.doc_freq: Dict[str, int] = self.doc_frequency(self.tokens)
        self.len: Tuple[List[int], float] = self.lenth(self.tokens)
        self.idfre: Dict[str, float] = self.idf(
            self.doc_freq, len(self.tokens)
            )

        self.export: BM25Index = BM25Index(
            mtime_index_file=Chunker.get_file_mtime(
                str(self.dest / Chunker.exported_format)),
            term_freqs=self.t_freq,
            doc_lens=self.len[0],
            avg_dl=self.len[1],
            idf=self.idfre,
            chunks=[ch[0] for ch in self.chunks],
            embedding=embedding
        )
        return self.save()

    def search_multy(self, data: Dict[str, List[RagQuestion]],
                     ind: BM25Index, k: int = 5) -> Path:
        """Execute hybrid searches for multiple questions in a dataset.

        Args:
            data: Dataset containing questions and their optional identifiers.
            ind: Loaded hybrid index containing embeddings and source metadata.
            k: Maximum number of sources to retrieve per question.

        Returns:
            Path: Path to the saved dataset search results.
        """

        res: List[SearchResults] = []
        if (ind.embedding is None):
            raise UsageError("embedding did found on loads.\n"
                             "run index with --hybrid then try again")

        qts = [
            dict(
                question=qt.get("question"),
                question_id=qt.get("question_id")
            )
            for qt in data['rag_questions']
            ]
        with tqdm(qts, desc="Searching", unit=" Question") as group:
            for qt in group:
                if (qt['question'] is None
                        or qt["question"] in [ele["question"] for ele in res]):
                    continue
                bm25 = self.search(qt['question'].lower())
                res.append({
                    "question_id": qt.get("question_id") or str(uuid.uuid4()),
                    "question": qt["question"],
                    "sources": self.hybrid_resolve(
                        ind.embedding, bm25, qt["question"], ind.chunks, k)
                })

        self.dataset_search = StudentSearchResults(
            search_results=[
                MinimalSearchResults(
                    question_id=ele['question_id'],
                    question=ele['question'],
                    retrieved_sources=ele['sources']
                ) for ele in res
            ],
            k=k
        )
        return self.save_dataset()

    def hybrid_resolve(self, embedding: np.ndarray,
                       bm25: List[Tuple[float, int]],
                       query: str, chunks: List[MinimalSource],
                       k: int = 5
                       ) -> List[MinimalSource]:
        """Combine lexical and vector retrieval results using reciprocal rank
        fusion.

        Args:
            embedding: Matrix containing document embeddings.
            bm25: Ranked BM25 results represented by scores and chunk indices.
            query: Search query used to generate the query embedding.
            chunks: Source metadata corresponding to the indexed documents.
            k: Maximum number of sources to return.

        Returns:
            List[MinimalSource]: Top-ranked sources after hybrid ranking.
        """
        query_vectore: np.ndarray = self.vectorize(query)
        vector_scores: np.ndarray = self.cosine_similarity(
            embedding, query_vectore)
        self.last_resolved: List[MinimalSource] = self.rrf(
            vector_scores, bm25, chunks, k)
        return self.last_resolved

    def vectorize(self, data: List[str] | str) -> np.ndarray:
        """Generate vector embeddings for input text using Sentence
        Transformers.

        Args:
            data: Single text string or list of text strings to encode.

        Returns:
            np.ndarray: Generated embedding vectors as a NumPy array.
        """
        return cast(np.ndarray, self.model.encode(
            data, convert_to_numpy=True
        ))

    def cosine_similarity(self, chunk_embeddings: np.ndarray,
                          query_vector: np.ndarray) -> np.ndarray:
        """Calculate cosine similarity between document and query embeddings.

        Args:
            chunk_embeddings: Matrix containing document embedding vectors.
            query_vector: Embedding vector representing the search query.

        Returns:
            np.ndarray: Cosine similarity scores for all document embeddings.
        """
        dot_products = np.dot(chunk_embeddings, query_vector)
        query_norm = np.linalg.norm(query_vector)
        chunk_norms = np.linalg.norm(chunk_embeddings, axis=1)

        scores: np.ndarray = dot_products / (query_norm * chunk_norms + 1e-9)
        return scores

    def rrf(self, vector_scores: np.ndarray,
            bm25_scores: List[Tuple[float, int]],
            chunks: List[MinimalSource], k: int = 5, k_rrf: int = 60
            ) -> List[MinimalSource]:

        """Fuse BM25 and vector rankings using reciprocal rank fusion.

        Args:
            vector_scores: Cosine similarity scores for indexed documents.
            bm25_scores: Ranked BM25 results represented by scores and chunk
            indices.
            chunks: Source metadata corresponding to the indexed documents.
            k: Maximum number of sources to return.
            k_rrf: Constant used to calculate reciprocal rank fusion scores.
                Defaults to 60.

        Returns:
            List[MinimalSource]: Top-ranked sources after combining both
            rankings.
        """
        # 1. Rank and slice top 20 candidates from vector scores
        vector_ranked_indices = np.argsort(vector_scores)[::-1][:20]
        vector_ranked = [(float(vector_scores[idx]), int(idx))
                         for idx in vector_ranked_indices]

        # 2. Slice top 20 candidates from bm25 scores
        bm25_ranked: List[Tuple[float, int]] = bm25_scores[:20]

        rrf_scores: dict = defaultdict(float)

        # 3. Accumulate RRF scores from BM25
        for rank, (score, chunk_idx) in enumerate(bm25_ranked, start=1):
            rrf_scores[chunk_idx] += 1.0 / (k_rrf + rank)

        # 4. Accumulate RRF scores from Vector search
        for rank, (score, chunk_idx) in enumerate(vector_ranked, start=1):
            rrf_scores[chunk_idx] += 1.0 / (k_rrf + rank)

        # 5. Sort fused results descending by RRF score
        sorted_hybrid = sorted(rrf_scores.items(), key=lambda x: x[1],
                               reverse=True)

        # 6. Map back to top K MinimalSource objects
        top_sources = []
        for chunk_idx, _ in sorted_hybrid[:k]:
            source_meta = chunks[chunk_idx]
            top_sources.append(source_meta)

        return top_sources
