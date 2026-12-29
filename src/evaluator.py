from pathlib import Path
from typing import Any, List
import json
from src.error import Error
from src.models import (StudentSearchResults,
                        RagDataset, AnsweredQuestion, MinimalSource)
from pydantic import ValidationError
import sys


class Evaluator:
    """Evaluate retrieval results against a ground-truth RAG dataset."""

    def __init__(self, src: Path, s_truth: Path, k: int) -> None:
        """Initialize the evaluator with student results and ground-truth data.

        Args:
            src: Path to the student's retrieved search results.
            s_truth: Path to the ground-truth RAG dataset.
            k: Number of top-ranked results considered during evaluation.
        """
        self.src: Path = src
        self.s_truth: Path = s_truth
        self.k: int = k

    def run(self) -> None:
        """Execute the retrieval evaluation and display Recall@K metrics."""
        try:
            search_res: StudentSearchResults = (
                StudentSearchResults.model_validate(self.load(self.src)))
        except ValidationError:
            print(f"Data: {self.src} is not valid "
                  f"{StudentSearchResults.__name__}", file=sys.stderr)
            sys.exit(1)
        try:
            source_truth: RagDataset = (
                RagDataset.model_validate(self.load(self.s_truth)))
        except ValidationError:
            print(f"Data: {self.src} is not valid "
                  f"{RagDataset.__name__}", file=sys.stderr)
            sys.exit(1)
        print("Student data is valid: True")
        print("Total number of questions: ", len(source_truth.rag_questions))
        print("Total number of questions with student sources: ",
              len(search_res.search_results))
        print()
        print("Evaluation Results", "=" * 30, sep="\n")
        print("Question evaluated:  ", len(source_truth.rag_questions))
        recall_01: float = self.recall(search_res, source_truth, 1)
        recall_03: float = self.recall(search_res, source_truth, 3)
        recall_05: float = self.recall(search_res, source_truth, 5)
        recall_10: float = self.recall(search_res, source_truth, 10)
        self.__output__(recall_01, 1)
        self.__output__(recall_03, 3)
        self.__output__(recall_05, 5)
        self.__output__(recall_10, 10)

    def load(self, src: Path) -> Any:
        """Load and deserialize JSON data from a file.

        Args:
            src: Path to the JSON file.

        Returns:
            Any: Deserialized JSON data.
        """
        if (not src.exists()):
            raise FileNotFoundError("invalid path"
                                    f"{src} not founded")
        data: list = []
        try:
            with open(src.__str__(), 'r', encoding='utf-8') as fp:
                data = json.load(fp)
            return data

        except Exception as e:
            raise Error(e)

    def _is_hit(self, retrieved: MinimalSource, gold: MinimalSource,
                min_overlap: float = 0.1) -> bool:
        """Determine whether a retrieved source overlaps with a ground-truth
        source.

        Args:
            retrieved: Source returned by the retrieval system.
            gold: Corresponding ground-truth source.
            min_overlap: Minimum required overlap ratio relative to the
                ground-truth source length. Defaults to 0.1.

        Returns:
            bool: True if the overlap meets the required threshold,
            False otherwise.
        """
        if retrieved.file_path != gold.file_path:
            return False
        overlap = (min(retrieved.last_character_index,
                       gold.last_character_index) - max(
                           retrieved.first_character_index,
                           gold.first_character_index))
        gold_len = gold.last_character_index - gold.first_character_index
        return gold_len > 0 and overlap / gold_len >= min_overlap

    def recall(self, data: StudentSearchResults, src: RagDataset,
               n: int) -> float:
        """Calculate retrieval Recall@K against the ground-truth dataset.

        Args:
            data: Student search results to evaluate.
            src: Ground-truth RAG dataset.
            n: Number of top-ranked retrieved sources to consider.

        Returns:
            float: Proportion of evaluated questions with at least one
                relevant retrieved source.
        """
        found: int = 0
        total: int = 0
        for quest in src.rag_questions:
            hits: int = 0
            if not isinstance(quest, AnsweredQuestion):
                continue
            if len(quest.sources) == 0:
                continue
            total += 1
            id: str = quest.question_id
            student_sources: List[List[MinimalSource]] = [
                e.retrieved_sources for e in data.search_results
                if e.question_id == id]
            if len(student_sources) == 0:
                raise ValueError("recall error")
            student_source: List[MinimalSource] = student_sources[0]
            t_source: MinimalSource = quest.sources[0]
            for e in student_source[:n]:
                hits += 1 if self._is_hit(e, t_source) else 0
            found += 1 if hits > 0 else 0
        if total == 0:
            raise ValueError("no questions to evaluate")
        return found / total

    @staticmethod
    def __output__(n: float, k: int) -> None:
        """Display a Recall@K metric in decimal and percentage formats.

        Args:
            n: Calculated recall value.
            k: Retrieval cutoff used for the evaluation.
        """
        print(f"Recall@{k}: {round(n, 2)} ({round(n * 100, 1)}%)")
