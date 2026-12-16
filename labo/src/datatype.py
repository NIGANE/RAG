from typing import TypedDict, List, Dict, Tuple
from src.models import MinimalSource
from pydantic import BaseModel, ConfigDict
import numpy as np


class RagQuestion(TypedDict):
    """Represent a question in a retrieval-augmented generation dataset.

    Attributes:
        question_id: Optional identifier associated with the question.
        question: Text of the question.
    """
    question_id: str | None
    question: str


class BM25Index(BaseModel):
    """Store lexical search index data and associated document embeddings.

    Attributes:
        mtime_index_file: Last modification timestamp of the index file.
        term_freqs: Term frequencies for each indexed document.
        doc_lens: Token count of each indexed document.
        avg_dl: Average document length across the indexed collection.
        idf: Inverse document frequency values for indexed terms.
        chunks: Source metadata associated with indexed documents.
        embedding: Document embedding matrix, if available.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    mtime_index_file: float
    term_freqs: List[Dict[str, int]]
    doc_lens: List[int]
    avg_dl: float
    idf: Dict[str, float]
    chunks: List[MinimalSource]
    embedding: np.ndarray | None


class SearchResults(TypedDict):
    """Represent the retrieved sources associated with a search question.

    Attributes:
        question_id: Identifier of the corresponding question.
        question: Original search question.
        sources: Retrieved document sources relevant to the question.
    """
    question_id: str
    question: str
    sources: List[MinimalSource]


class ChunkResuls(BaseModel):
    """Store processed document chunks and their file modification metadata.

    Attributes:
        size: Maximum chunk size used during processing.
        chunks: Generated text chunks paired with their source metadata.
        ut_files: Mapping of file paths to their last modification timestamps.
    """
    size: int
    chunks: List[Tuple[MinimalSource, str]]
    ut_files: Dict[str, float]
