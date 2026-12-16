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


class VectorIndexer(Indexer):
    """Implement retrieval by vector search."""
    def __init__(self, dest: str = 'data/process',
                 llm: str = "all-MiniLM-L6-v2") -> None:
        """Initialize the vector indexer and its sentence embedding model.

        Args:
            dest: Directory used to store processed data and index files.
                Defaults to "data/process".
            llm: Name or identifier of the SentenceTransformer model used to
                generate text embeddings. Defaults to "all-MiniLM-L6-v2".
        """
        super().__init__(dest)
        self.model: SentenceTransformer = SentenceTransformer(llm)

    def tokenize_chunks(self) -> Path:
        """Tokenize document chunks and build a hybrid BM25 and vector index.

        Returns:
            Path: Path to the saved index file. Returns an empty Path if no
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
                unit=" chunks", total=len(self.chunks) + 5
                ) as group:
            for ch in group:
                self.tokens.append(self.split(ch[1]))
                data.append(ch[1])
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
        """Perform vector searches for multiple questions using a hybrid index.

        Args:
            data: Dictionary containing the collection of RAG questions under
                the "rag_questions" key.
            ind: BM25 index containing the document chunks and their vector
                embeddings.
            k: Maximum number of source chunks to retrieve per question.
                Defaults to 5.

        Returns:
            Path: Path to the saved JSON file containing the search results.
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
                res.append({
                    "question_id": qt.get("question_id") or str(uuid.uuid4()),
                    "question": qt["question"],
                    "sources": self.vector_search(
                        ind.embedding, qt["question"], ind.chunks, k)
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

    def vector_search(self, embedding: np.ndarray, query: str,
                      chunks: List[MinimalSource], k: int = 5
                      ) -> List[MinimalSource]:
        """Retrieve the most relevant document chunks using vector similarity.

        Args:
            embedding: Matrix containing the vector embeddings of the document
                chunks.
            query: Text query used to retrieve relevant document chunks.
            chunks: List of source references corresponding to the document
                embeddings.
            k: Maximum number of source chunks to retrieve. Defaults to 5.

        Returns:
            List[MinimalSource]: Source references corresponding to the top-k
                most similar document chunks.
        """
        query_vector: np.ndarray = self.vectorize(query)
        vector_scores: np.ndarray = self.cosine_similarity(
            embedding, query_vector)
        vector_scores = np.argsort(vector_scores)[::-1]
        self.last_resolved = [chunks[int(id)] for id in vector_scores][:k]
        return self.last_resolved

    def vectorize(self, data: List[str] | str) -> np.ndarray:
        """Convert text into numerical vector embeddings.

        Args:
            data: Text string or list of text strings to encode.

        Returns:
            np.ndarray: Vector representation or matrix of vector
            representations generated by the embedding model.
        """
        return cast(
            np.ndarray,
            self.model.encode(data, convert_to_numpy=True)
            )

    def cosine_similarity(self, chunk_embeddings: np.ndarray,
                          query_vector: np.ndarray) -> np.ndarray:
        """Calculate cosine similarity between document embeddings and a
        query vector.

        Args:
            chunk_embeddings: Matrix containing the vector embeddings of
                document chunks.
            query_vector: Vector representation of the search query.

        Returns:
            np.ndarray: One-dimensional array containing the cosine similarity
                scores between the query vector and each document embedding.
        """
        dot_products: Any = np.dot(chunk_embeddings, query_vector)
        query_norm: Any = np.linalg.norm(query_vector)
        chunk_norms: Any = np.linalg.norm(chunk_embeddings, axis=1)

        scores: np.ndarray = dot_products / (query_norm * chunk_norms + 1e-9)
        return scores
