from src.models import (StudentSearchResults, MinimalSource,
                        MinimalAnswer, StudentSearchResultsAndAnswer)
from typing import Dict, List, Optional, Any, Tuple
from src.error import DataValidation
from src.indexer import BM25Index
from pydantic_core import ErrorDetails
from pydantic import ValidationError
from src.datatype import RagQuestion
from src.error import UsageError
from src.chunker import Chunker
from src.agent import Agent
from pathlib import Path
from tqdm import tqdm
import json
from src.lexical_index import LexicalIndexer
from src.hybrid_index import HybridIndexer
from src.vector_index import VectorIndexer
import sys
import os
from django.core.management import execute_from_command_line
from src.evaluator import Evaluator


class Controller:
    """
    Provides static methods for validating CLI arguments, loading JSON data,
    indexing documents, and performing dataset and query searches.
    """
    def __init__(self) -> None:
        """Initializes the controller."""
        pass

    @staticmethod
    def validate_paths(*paths: Tuple[str, str]) -> None:
        """Validates required path arguments.

        Args:
            *paths: Tuples containing an argument name and its supplied value.

        Raises:
            UsageError: If a required path argument is missing or invalid.
        """
        for p in paths:
            if (p[1] is True or not p[1]):
                raise UsageError(
                    f"missing 1 required positional argument '{p[0]}'")

    @staticmethod
    def validate_numeric(*numbers: Tuple[str, int | str, None | int]) -> None:
        """Validates numeric arguments against their expected constraints.

        Args:
            *numbers: Tuples containing an argument name, its value, and an
                optional maximum allowed value.
        """
        for n in numbers:
            if (isinstance(n[1], str) and not n[1].isnumeric()):
                raise UsageError(
                    f"arg '{n[0]}' is not an integer got '{n[1]}'")
            if (isinstance(n[1], int) and n[1] < 0):
                raise UsageError(
                    f"invalid value, expected positive integer got'{n[1]}'"
                )
            if (len(n) > 2 and isinstance(n[1], int) and n[2] is not None and
                    (n[1] > n[2] or n[1] < 0)):
                raise UsageError(
                    f"'{n[0]}' must be valid integer with "
                    f"the range  '0 < {n[0]} <= {n[2]}'")
            if (isinstance(n[1], bool)):
                raise UsageError(
                    f"missing 1 optional argument value '--{n[0]}'?")

    @staticmethod
    def fetch_json(path: Path) -> Any:
        """Loads and parses JSON data from a file.

        Args:
            path: Path to the JSON file.

        Returns:
            Any: The deserialized JSON content.
        """
        if (not path.exists()):
            raise FileNotFoundError(f"file not found '{path}'")
        if path.is_dir():
            raise UsageError(f"'{path.__str__()}' is a directory")
        try:
            with open(path, 'r') as f:
                return json.load(f)
        except Exception as e:
            raise UsageError(e)

    @staticmethod
    def index(path: Path, hybrid: str = '', vector: str = '',
              max_chunk_size: int = 2000
              ) -> None:
        """Ingest and index documents using the selected indexing strategy.

        Args:
            hybrid (str): Flag indicating whether to use hybrid indexing.
                Defaults to an empty string.
            vector (str): Flag indicating whether to use vector indexing.
                Defaults to an empty string.
            max_chunk_size (int): Maximum size allowed for each text chunk.
                Defaults to 2000.

        Returns:
            None: Completes the ingestion and indexing process, then prints
                the directory where the generated indices are saved.
        """
        Controller.validate_numeric(
            ("max_chunk_size", max_chunk_size, 2000)
        )
        if isinstance(vector, str) and len(vector) > 0:
            raise UsageError(f"unkonwn argument '{vector}'")
        if (isinstance(hybrid, str) and len(hybrid) > 0):
            raise UsageError(f"unknown argument '{hybrid}'")
        if hybrid is True and vector is True:
            raise UsageError("must use only one flag [--hybrid | --vector]")

        Chunker(str(path / 'raw'), max_size=max_chunk_size)
        indexer: HybridIndexer | VectorIndexer | LexicalIndexer
        if (hybrid is True):
            indexer = HybridIndexer()
        elif vector is True:
            indexer = VectorIndexer()
        else:
            indexer = LexicalIndexer()
        dest: Path = indexer.tokenize_chunks()
        if (not dest):
            return Controller.index(path, hybrid, vector, max_chunk_size)
        print(f"Ingestion complete! Indices saved under {dest.parent}")

    @staticmethod
    def search(query: str = '', path: Path = Path(''), k: int = 5,
               hybrid: str = '', vector: str = '') -> None:
        """Retrieves and displays the most relevant document chunks.

        Args:
            query: Search query used to retrieve relevant document chunks.
            path: Root directory containing the processed documents and index.
            k: Maximum number of relevant chunks to retrieve.
            hybrid: Flag enabling hybrid retrieval.
            vector: Flag enabling vector retrieval.

        Returns:
            None.
        """
        Controller.validate_paths(
            ("query", query)
        )
        Controller.validate_numeric(
            ("k", k, None)
        )
        if (isinstance(hybrid, str) and len(hybrid) > 0):
            raise UsageError(f"unknown argument '{hybrid}'")
        if (isinstance(vector, str) and len(vector) > 0):
            raise UsageError(f"unknown argument '{vector}'")
        if hybrid is True and vector is True:
            raise UsageError("must use only one flag [--hybrid | --vector]")

        ps_path: Path = path / 'process'
        ind: HybridIndexer | VectorIndexer | LexicalIndexer
        if (hybrid is True):
            ind = HybridIndexer(str(ps_path))
        elif (vector is True):
            ind = VectorIndexer()
        else:
            ind = LexicalIndexer(str(ps_path))
        loads: Optional[BM25Index] = ind.load(ps_path)

        if (not loads):
            Controller.index(path, hybrid, vector)
            return Controller.search(query, path, k, hybrid, vector)
        sources: List[MinimalSource] = []
        bm25_scores: List[Tuple[float, int]] | None = (
            ind.search(query) if not vector else None)
        if (hybrid is True or vector is True) and loads.embedding is None:
            raise UsageError("embeddings are not founded on index file.\n"
                             "run index with --vector then try again")
        if (hybrid is True):
            sources = ind.hybrid_resolve(
                loads.embedding, bm25_scores, query, loads.chunks, k)
        elif vector is True:
            sources = ind.vector_search(
                loads.embedding, query, loads.chunks, k)
        else:
            if bm25_scores:
                sources = ind.fetch_query_chunks(bm25_scores, k)
        for source in sources:
            print(f"{source.file_path} [{source.first_character_index}:",
                  f"{source.last_character_index}]", sep="")

    @staticmethod
    def search_dataset(dataset_path: str = '', k: int = 5,
                       save_directory: str = '', path: Path = Path(''),
                       hybrid: str = '', vector: str = '') -> None:
        """Executes retrieval against a dataset and saves the search results.

        Args:
            dataset_path: Path to the JSON dataset containing RAG questions.
            k: Maximum number of relevant chunks to retrieve per question.
            save_directory: Directory used by the selected indexing strategy.
            path: Root directory containing the processed documents and index.
            hybrid: Flag enabling hybrid retrieval.
            vector: Flag enabling vector retrieval.

        Returns:
            None.
        """
        Controller.validate_paths(
            ("dataset_path", dataset_path),
            ("save_directory", save_directory)
        )
        Controller.validate_numeric(
            ('k', k, None)
        )
        if (isinstance(hybrid, str) and len(hybrid) > 0):
            raise UsageError(f"unknown argument '{hybrid}'")
        if (isinstance(vector, str) and len(vector) > 0):
            raise UsageError(f"unknown argument '{vector}'")

        src = Path(dataset_path)
        data: Dict[str, List[RagQuestion]] = Controller.fetch_json(src)
        if (not data):
            raise UsageError(f"the feeded file is empty '{src}'")
        if (not data.get('rag_questions')):
            raise UsageError(
                'the given file does not contain rag_questions'
                f" {src}")
        if (hybrid is True and vector is True):
            raise UsageError("must use only one flag [--hybrid | --vector]")

        indexer: HybridIndexer | VectorIndexer | LexicalIndexer
        if (hybrid is True):
            indexer = HybridIndexer(save_directory)
        elif vector is True:
            indexer = VectorIndexer(save_directory)
        else:
            indexer = LexicalIndexer(save_directory)

        loads: Optional[BM25Index] = indexer.load(path / 'process')
        if (not loads):
            Controller.index(path, hybrid, vector)
            return Controller.search_dataset(
                dataset_path, k, save_directory, path, hybrid, vector)
        if (hybrid is True or vector is True) and loads.embedding is None:
            raise UsageError("embeddings are not founded on index file.\n"
                             "run index with --vector then try again")

        dest: Path = indexer.search_multy(data, loads, k)
        print(f"Saved student_search_results to {dest}")

    @staticmethod
    def answer(query: str = '', k: int = 5, hybrid: str = '',
               path: Path = Path(''), vector: str = '',
               model: str = '') -> None:
        """Generates an answer to a query using retrieved document chunks.

        Args:
            query: User query to answer.
            k: Maximum number of relevant chunks to retrieve.
            hybrid: Flag enabling hybrid retrieval.
            path: Root directory containing the processed documents and index.
            vector: Flag enabling vector retrieval.
            model: Hugging Face model identifier used for answer generation.
                Defaults to the Agent's default model when empty.

        Returns:
            None.
        """
        if (query == ''):
            raise UsageError("missing 1 required positional argument 'qeury'")
        Controller.validate_numeric(
            ("k", k, None)
        )
        if (isinstance(hybrid, str) and len(hybrid) > 0):
            raise UsageError(f"unknown argument '{hybrid}'")
        if (isinstance(vector, str) and len(vector) > 0):
            raise UsageError(f"unknown argument '{vector}'")
        if (vector is True and hybrid is True):
            raise UsageError("must use only one flag [--hybrid | --vector]")

        ps_path: Path = path / 'process'
        ind: HybridIndexer | VectorIndexer | LexicalIndexer
        if (hybrid is True):
            ind = HybridIndexer()
        elif (vector is True):
            ind = VectorIndexer()
        else:
            ind = LexicalIndexer()
        loads: Optional[BM25Index] = ind.load(ps_path)
        if (not loads):
            Controller.index(path, hybrid, vector)
            return Controller.search(query, path, k, hybrid, vector)
        if (hybrid is True or vector is True) and loads.embedding is None:
            raise UsageError("embeddings are not founded on index file.\n"
                             "run index with --vector then try again")

        sources: List[MinimalSource] = []
        bm25: List[Tuple[float, int]] | None = (
            ind.search(query) if not vector else None)
        if (hybrid is True):
            sources = ind.hybrid_resolve(loads.embedding, bm25, query,
                                         loads.chunks, k)
        elif (vector is True):
            sources = ind.vector_search(
                loads.embedding, query, loads.chunks, k)
        else:
            if bm25:
                sources = ind.fetch_query_chunks(bm25, k)
        print(sources)

        agent: Agent = Agent(model=model) if model else Agent()
        res: Dict[str, str] = agent.inference(sources, query)
        print("Answer: ", res['generated_text'])

    @staticmethod
    def answer_dataset(student_search_results_path: str = '',
                       save_directory: str = '',
                       path: Path = Path(''),
                       model: str = '') -> None:

        """Generates answers for all questions in previously retrieved results.

        Args:
            student_search_results_path: Path to the JSON file containing
                previously generated retrieval results.
            save_directory: Directory where the generated answers are saved.
            path: Root directory associated with the project.
            model: Hugging Face model identifier used for answer generation.
                Defaults to the Agent's default model when empty.

        Returns:
            None.
        """

        Controller.validate_paths(
            ("student_search_results_path", student_search_results_path),
            ("save_directory", save_directory)
        )

        src: Path = Path(student_search_results_path)
        d_search: Any = Controller.fetch_json(src)
        try:
            obj: StudentSearchResults = StudentSearchResults.model_validate(
                d_search)
        except ValidationError as e:
            err: ErrorDetails = e.errors()[0]
            raise DataValidation(f"{err['type']} {err['loc'][0]}, {err['msg']}"
                                 + " on data source" +
                                 f"{src}")
        print(f"loaded {len(obj.search_results)} questions ...")
        data: List[MinimalAnswer] = []
        agent: Agent = Agent(model) if model else Agent()
        with tqdm(obj.search_results,
                  desc="Answering", unit=" Qestion") as update:
            for ele in update:
                res = agent.inference(ele.retrieved_sources, ele.question)
                data.append(
                    MinimalAnswer(
                        question_id=ele.question_id,
                        question=ele.question,
                        retrieved_sources=ele.retrieved_sources,
                        answer=res['generated_text']
                    )
                )
        final_results: StudentSearchResultsAndAnswer = (
            StudentSearchResultsAndAnswer(search_results=data, k=obj.k))
        dest: Path = agent.save(final_results, Path(save_directory))
        print(f"Saved student_search_results_and_answer to {dest}")

    @staticmethod
    def evaluate(student_search_results_path: str = '',
                 dataset_path: str = '', k: int = 5) -> None:
        """Evaluates retrieval results against a reference dataset.

        Args:
            student_search_results_path: Path to the JSON file containing
                student search results.
            dataset_path: Path to the reference dataset.
            k: Number of retrieved results considered during evaluation.
        Returns:
            None.
        """
        Controller.validate_paths(
            ("student_search_results_path", student_search_results_path),
            ("dataset_path", dataset_path)
        )
        Controller.validate_numeric(
            ('k', k, None)
        )
        evaluator: Evaluator = Evaluator(Path(student_search_results_path),
                                         Path(dataset_path), k)
        evaluator.run()

    @staticmethod
    def api(*args: Any) -> None:
        """Starts the Django development server.

        Args:
            *args: Additional arguments accepted by the method but currently
                unused.

        Returns:
            None.
        """
        src_dir = Path(__file__).resolve().parent
        if str(src_dir) not in sys.path:
            sys.path.insert(0, str(src_dir))
        os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'src.core.settings')
        sys.argv = ["manage.py", "runserver", "localhost:8080"]
        execute_from_command_line(sys.argv)
