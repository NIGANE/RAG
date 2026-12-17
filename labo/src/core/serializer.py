from rest_framework.serializers import (Serializer, ValidationError,
                                        BooleanField, CharField, ListField,
                                        DictField, IntegerField)
from collections import defaultdict
from typing import Dict, List, Any
from src.models import MinimalSearchResults, StudentSearchResults
from pydantic import ValidationError as PydanticError


class IndexSerializer(Serializer):
    """Validate configuration parameters for document indexing.

    Attributes:
        max_chunk_size: Maximum number of characters per document chunk.
        vector: Whether to enable vector-based indexing.
        hybrid: Whether to enable hybrid indexing.
    """
    max_chunk_size: int = IntegerField(min_value=1, max_value=2000,
                                       default=2000)
    vector: bool = BooleanField(default=False)
    hybrid: bool = BooleanField(default=False)

    def validate(self, attrs: Dict[str, Any]
                 ) -> Dict[str, Any]:
        """Validate indexing configuration and reject conflicting options.

        Args:
            attrs: Dictionary containing the validated indexing fields.

        Returns:
            Dict[str, Any]: Validated indexing configuration.
        """
        errors: dict = defaultdict()
        if attrs.get('vector') is True and attrs.get('hybrid') is True:
            errors['hybrid-vector'] = [
                "must use only one flag ['vector' | 'hybrid']"]
        incoming = set(self.initial_data.keys())
        allowed = set(attrs.keys())
        extra = incoming - allowed
        for e in extra:
            errors[e] = [
                "Unexpected field"
            ]
        if len(errors) > 0:
            raise ValidationError(dict(errors))
        return attrs


class SearchSerializer(Serializer):
    """Validate parameters for document search requests.

    Attributes:
        query: Search query with a maximum length of 255 characters.
        vector: Whether to use vector-based search.
        hybrid: Whether to use hybrid search.
        k: Maximum number of results to retrieve.
    """
    query: str = CharField(max_length=255)
    vector: bool = BooleanField(default=False)
    hybrid: bool = BooleanField(default=False)
    k: int = IntegerField(default=5)

    def validate(self, attrs: Dict[str, Any]
                 ) -> Dict[str, Any]:
        """Validate search parameters and reject conflicting options.

        Args:
            attrs: Dictionary containing the validated search fields.

        Returns:
            Dict[str, Any]: Validated search configuration.
        """
        errors: dict = defaultdict()
        if attrs.get('vector') is True and attrs.get('hybrid') is True:
            errors['hybrid-vector'] = [
                "must use only one flag ['vector' | 'hybrid']"]
        incoming = set(self.initial_data.keys())
        allowed = set(attrs.keys())
        extra = incoming - allowed
        for e in extra:
            errors[e] = [
                "Unexpected field"
            ]
        if len(errors) > 0:
            raise ValidationError(dict(errors))
        return attrs


class SearchDatasetSerializer(Serializer):
    """Validate dataset-based document search requests.

    Attributes:
        dataset: Dataset containing non-empty lists of search questions.
        vector: Whether to use vector-based search.
        hybrid: Whether to use hybrid search.
        k: Maximum number of results to retrieve per question.
    """
    dataset: Dict[str, list] = DictField(allow_empty=False,
                                         child=(ListField(allow_empty=False)))
    vector: bool = BooleanField(default=False)
    hybrid: bool = BooleanField(default=False)
    k: int = IntegerField(default=5)

    def validate(self, attrs: Dict[str, Any]
                 ) -> Dict[str, Any | dict]:
        """Validate dataset structure and search configuration.

        Args:
            attrs: Dictionary containing the validated dataset and search
            options.

        Returns:
            Dict[str, Any | dict]: Validated dataset search configuration.
        """
        errors: Dict[str, list[str]] = {}
        if attrs.get('vector') is True and attrs.get('hybrid') is True:
            errors['hybrid-vector'] = [
                "must use only one flag ['vector' | 'hybrid']"]
        if attrs['dataset'].get('rag_questions') is None:
            errors['dataset'] = [
                "dataset doesnt contain 'rag_questions' key"
            ]
        incoming = set(self.initial_data.keys())
        allowed = set(attrs.keys())
        extra = incoming - allowed
        for e in extra:
            errors[e] = [
                "Unexpected field"
            ]
        if len(errors) > 0:
            raise ValidationError(dict(errors))
        return attrs


class AnswerSerializer(Serializer):
    """Validate parameters for answer generation requests.

    Attributes:
        query: Input query with a maximum length of 255 characters.
        vector: Whether to use vector-based retrieval.
        hybrid: Whether to use hybrid retrieval.
        k: Maximum number of context sources to retrieve.
    """
    query: str = CharField(max_length=255)
    vector: bool = BooleanField(default=False)
    hybrid: bool = BooleanField(default=False)
    k: int = IntegerField(default=5)
    model: str = CharField(max_length=255, default=None)

    def validate(self, attrs: Dict[str, Any]
                 ) -> Dict[str, Any]:
        """Validate answer generation parameters and reject conflicting
        options.

        Args:
            attrs: Dictionary containing the validated request fields.

        Returns:
            Dict[str, Any]: Validated answer generation configuration.
        """
        errors: dict = defaultdict()
        if attrs.get('vector') is True and attrs.get('hybrid') is True:
            errors['hybrid-vector'] = [
                "must use only one flag ['vector' | 'hybrid']"]

        incoming = set(self.initial_data.keys())
        allowed = set(attrs.keys())
        extra = incoming - allowed
        for e in extra:
            errors[e] = [
                "Unexpected field"
            ]
        if len(errors) > 0:
            raise ValidationError(dict(errors))
        return attrs


class AnswerDatasetSerializer(Serializer):
    """Validate datasets containing previously retrieved search results.

    Attributes:
        search_results: Non-empty list of search result objects.
        k: Maximum number of results associated with each search query.
    """
    search_results: List[MinimalSearchResults] = ListField(allow_empty=False,
                                                           child=DictField())
    k: int = IntegerField(default=5)
    model: str = CharField(default=None, max_length=255)

    def validate(self, attrs: Dict[str, Any]
                 ) -> Dict[str, int | List[MinimalSearchResults]]:
        """Validate and deserialize a dataset of search results.

        Args:
            attrs: Dictionary containing search results and retrieval settings.

        Returns:
            Dict[str, Any]: Validated attributes with search results converted
                into a StudentSearchResults instance.
        """
        errors: dict = defaultdict()
        search_res: Any = attrs.get('search_results')
        k: Any = attrs.get('k')
        try:
            obj: StudentSearchResults = (
                        StudentSearchResults.model_validate(
                            {"search_results": search_res, "k": k}))
        except PydanticError:
            mess: str = "search_results is not a valid 'StudenSearchResluts'"
            errors['search_results'] = [mess]
        else:
            attrs['search_results'] = obj
        incoming = set(self.initial_data.keys())
        allowed = set(attrs.keys())
        extra = incoming - allowed
        for e in extra:
            errors[e] = [
                "Unexpected field"
            ]
        if len(errors) > 0:
            raise ValidationError(dict(errors))
        return attrs
