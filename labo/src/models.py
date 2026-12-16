from pydantic import BaseModel, Field
from typing import List, Union
import uuid


class MinimalSource(BaseModel):
    """Represent a minimal reference to a source document.

    Attributes:
        file_path: Path to the source document.
        first_character_index: Zero-based index of the first character in
        the source excerpt.
        last_character_index: Zero-based index marking the end of the source
        excerpt.
    """
    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """Represent a question that has not yet been answered.

    Attributes:
        question_id: Unique identifier assigned to the question.
            Generated automatically
            as a UUID if not explicitly provided.
        question: Text of the question.
    """
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """Represent a question that has not yet been answered.

    Attributes:
        question_id: Unique identifier assigned to the question.
            Generated automatically as a UUID if not explicitly provided.
        question: Text of the question.
    """
    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Represent a retrieval-augmented generation (RAG) dataset.

    Attributes:
        rag_questions: Collection of answered and unanswered questions included
            in the dataset.
    """
    rag_questions: List[Union[AnsweredQuestion, UnansweredQuestion]]


class MinimalSearchResults(BaseModel):
    """Represent the search results associated with a question.

    Attributes:
        question_id: Unique identifier of the question.
        question: Original question used for the search.
        retrieved_sources: List of source references retrieved
            for the question.
    """
    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Represent a search result together with its generated answer.

    Attributes:
        question_id: Unique identifier of the question.
        question: Original question used for the search.
        retrieved_sources: List of source references retrieved
        for the question.
        answer: Generated answer based on the retrieved sources.
    """
    answer: str


class StudentSearchResults(BaseModel):
    """Represent search results generated for a student evaluation.

    Attributes:
        search_results: Collection of search results associated with
        student questions.
        k: Number of sources retrieved per question.
    """
    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Represent student search results together with their generated answers.

    Attributes:
        search_results: Collection of search results containing questions,
            retrieved sources, and generated answers.
        k: Number of sources retrieved per question.
    """
    search_results: List[MinimalAnswer]
    k: int
