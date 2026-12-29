from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework.request import Request
from typing import Tuple, Optional, List, Dict
from src.error import UsageError, DataValidation
from src.chunker import Chunker
from src.lexical_index import LexicalIndexer
from src.hybrid_index import HybridIndexer
from src.vector_index import VectorIndexer
from src.datatype import RagQuestion
from pathlib import Path
from src.datatype import BM25Index
from src.controller import Controller as ctr
from src.models import (MinimalSource, MinimalAnswer, StudentSearchResults,
                        StudentSearchResultsAndAnswer)
import os
from rest_framework import status
from src.agent import Agent
from tqdm import tqdm
from src.core.serializer import (SearchSerializer, IndexSerializer,
                                 SearchDatasetSerializer, AnswerSerializer,
                                 AnswerDatasetSerializer)


class Controller:
    """Handle API endpoints for document indexing and search operations."""
    @staticmethod
    @api_view(['GET'])
    def index(req: Request) -> Response:
        """Generate search indices from the configured document chunks.

        Args:
            req: HTTP request containing the indexing configuration.

        Returns:
            Response: HTTP response containing the indexing result or errors.
        """
        try:
            validator = IndexSerializer(data=req.data)
            if not validator.is_valid():
                return Response({
                    "errors": validator.errors
                }, status=status.HTTP_203_NON_AUTHORITATIVE_INFORMATION)
            size = validator._validated_data.get('max_chunk_size')
            vector = validator._validated_data.get('vector')
            hybrid = validator._validated_data.get('hybrid')

            Chunker(max_size=size)
            indexer: HybridIndexer | VectorIndexer | LexicalIndexer
            if hybrid:
                indexer = HybridIndexer()
            elif vector:
                indexer = VectorIndexer()
            else:
                indexer = LexicalIndexer()
            dest: Path = indexer.tokenize_chunks()
            if (not dest):
                raise SystemError("Internal Error")
            return Response({
                "message": ("Ingestion complete! "
                            f"Indices saved under {dest.parent}")
            }, status=status.HTTP_200_OK)
        except (BaseException, UsageError) as e:
            return Response({
                "error": e.__str__()
            }, status=status.HTTP_404_NOT_FOUND)

    @staticmethod
    @api_view(['POST'])
    def search(req: Request) -> Response:
        """Retrieve relevant document chunks matching a search query.

        Args:
            req: HTTP request containing the search query and retrieval
            options.

        Returns:
            Response: HTTP response containing retrieved resources or errors.
        """
        try:
            validator: SearchSerializer = SearchSerializer(data=req.data)
            if not validator.is_valid():
                return Response({
                    "errors": validator.errors
                }, status=status.HTTP_203_NON_AUTHORITATIVE_INFORMATION)
            vector: bool = validator._validated_data.get('vector')
            hybrid: bool = validator._validated_data.get('hybrid')
            query: str = validator._validated_data.get('query')
            k: int = validator._validated_data.get('k')

            ind: HybridIndexer | VectorIndexer | LexicalIndexer
            if hybrid:
                ind = HybridIndexer()
            elif vector:
                ind = VectorIndexer()
            else:
                ind = LexicalIndexer()

            loads: Optional[BM25Index] = ind.load(ind.dest)
            if (not loads):
                print("no loads founded\ngenerating new index files")
                ctr.index(ind.dest.parent, hybrid.__str__(), vector.__str__())
                return Controller.search(req._request)
            sources: List[MinimalSource] = []
            bm25_scores: List[Tuple[float, int]] | None = (
                ind.search(query) if not vector else None)
            if (hybrid is True or vector is True) and loads.embedding is None:
                raise UsageError("embeddings are not founded on index file")

            if isinstance(ind, HybridIndexer):
                if bm25_scores is not None and loads.embedding is not None:
                    sources = ind.hybrid_resolve(
                        loads.embedding, bm25_scores, query, loads.chunks, k)
            elif isinstance(ind, VectorIndexer):
                if loads.embedding is not None:
                    sources = ind.vector_search(
                        loads.embedding, query, loads.chunks, k)
            else:
                if bm25_scores:
                    sources = ind.fetch_query_chunks(bm25_scores, k)
            return Response({
                "resources": [src.model_dump() for src in sources]
            })
        except (Exception, UsageError) as e:
            return Response({
                "error": e.__str__()
            }, status=status.HTTP_404_NOT_FOUND)

    @staticmethod
    @api_view(['POST'])
    def search_dataset(req: Request) -> Response:
        """Evaluate a dataset using the configured search strategy.

        Args:
            req: HTTP request containing the dataset and search configuration.

        Returns:
            Response: HTTP response containing dataset search results or
            errors.
        """
        try:
            validator: SearchDatasetSerializer = SearchDatasetSerializer(
                data=req.data
            )
            if not validator.is_valid():
                return Response({
                    "errors": validator.errors
                }, status=status.HTTP_203_NON_AUTHORITATIVE_INFORMATION)
            vector: bool = validator._validated_data.get('vector')
            hybrid: bool = validator._validated_data.get('hybrid')
            dataset: Dict[str, List[RagQuestion]] = (
                validator._validated_data.get('dataset'))
            k: int = validator._validated_data.get('k')

            indexer: HybridIndexer | VectorIndexer | LexicalIndexer
            if hybrid:
                indexer = HybridIndexer()
            elif vector:
                indexer = VectorIndexer()
            else:
                indexer = LexicalIndexer()
            loads: Optional[BM25Index] = indexer.load(indexer.dest)
            if (not loads):
                ctr.index(indexer.dest.parent, hybrid.__str__(),
                          vector.__str__())
                return Controller.search_dataset(req)
            if (hybrid is True or vector is True) and loads.embedding is None:
                raise UsageError("embeddings are not founded on index file")
            dest: Path = indexer.search_multy(dataset, loads, k)
            data: Dict[str, str | list] = ctr.fetch_json(dest)
            os.remove(dest)
            return Response(data, status=status.HTTP_200_OK)

        except (Exception, UsageError) as e:
            return Response({
                "error": e.__str__()
            }, status=status.HTTP_404_NOT_FOUND)

    @staticmethod
    @api_view(['POST'])
    def answer(req: Request) -> Response:
        """Generate an answer to a query using retrieved document context.

        Args:
            req: HTTP request containing the query and search configuration.

        Returns:
            Response: HTTP response containing the generated answer or errors.
        """
        try:
            validator: AnswerSerializer = AnswerSerializer(data=req.data)
            if not validator.is_valid():
                return Response({
                    "errors": validator.errors
                }, status=status.HTTP_203_NON_AUTHORITATIVE_INFORMATION)

            query: str = validator._validated_data.get('query')
            hybrid: bool = validator._validated_data.get('hybrid')
            vector: bool = validator._validated_data.get('vector')
            k: int = validator._validated_data.get('k')
            model: str = validator._validated_data.get('model')

            ind: HybridIndexer | VectorIndexer | LexicalIndexer
            if hybrid:
                ind = HybridIndexer()
            elif vector:
                ind = VectorIndexer()
            else:
                ind = LexicalIndexer()
            loads: Optional[BM25Index] = ind.load(ind.dest)
            if (not loads):
                ctr.index(ind.dest.parent, hybrid.__str__(), vector.__str__())
                return Controller.search(req._request)
            if (hybrid is True or vector is True) and loads.embedding is None:
                raise UsageError("embeddings are not founded on index file")

            sources: List[MinimalSource] = []
            bm25: List[Tuple[float, int]] | None = (
                ind.search(query) if not vector else None)
            if (isinstance(ind, HybridIndexer)):
                if bm25 is not None and loads.embedding is not None:
                    sources = ind.hybrid_resolve(loads.embedding, bm25, query,
                                                 loads.chunks, k)
            elif (isinstance(ind, VectorIndexer)):
                if loads.embedding is not None:
                    sources = ind.vector_search(
                        loads.embedding, query, loads.chunks, k)
            else:
                if bm25:
                    sources = ind.fetch_query_chunks(bm25, k)

            agent: Agent = Agent(model) if model else Agent()
            res: Dict[str, str] = agent.inference(sources, query)
            return Response({
                "answer": res['generated_text']
            }, status=status.HTTP_200_OK)

        except (BaseException, UsageError) as e:
            return Response({
                "error": e.__str__()
            }, status=status.HTTP_404_NOT_FOUND)

    @staticmethod
    @api_view(['POST'])
    def answer_dataset(req: Request) -> Response:
        """Generate answers for all questions in a search results dataset.

        Args:
            req: HTTP request containing the dataset of search results.

        Returns:
            Response: HTTP response containing the generated answers and
            associated search results, or validation and processing errors.
        """
        try:
            validator: AnswerDatasetSerializer = (
                AnswerDatasetSerializer(data=req.data)
            )
            if not validator.is_valid():
                return Response({
                    "errors": validator.errors
                }, status=status.HTTP_203_NON_AUTHORITATIVE_INFORMATION)
            src: StudentSearchResults = (
                validator._validated_data.get('search_results'))
            model: str = validator._validated_data.get('model')

            data: List[MinimalAnswer] = []
            agent: Agent = Agent(model=model) if model else Agent()
            with tqdm(src.search_results,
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
            obj = StudentSearchResultsAndAnswer(
                search_results=data,
                k=src.k
            )
            return Response(obj.model_dump(), status=status.HTTP_200_OK)

        except (BaseException, UsageError, DataValidation) as e:
            return Response({
                "error": e.__str__()
            }, status=status.HTTP_404_NOT_FOUND)
