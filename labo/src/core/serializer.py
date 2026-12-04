from rest_framework.serializers import (Serializer, ValidationError,
                                        BooleanField, CharField, ListField,
                                        DictField, IntegerField)
from collections import defaultdict
from typing import Dict, List
from src.models import MinimalSearchResults, StudentSearchResults
from pydantic import ValidationError as PydanticError


class IndexSerializer(Serializer):
    max_chunk_size: int = IntegerField(min_value=1, max_value=2000,
                                       default=2000)
    vector: bool = BooleanField(default=False)
    hybrid: bool = BooleanField(default=False)

    def validate(self, attrs: Dict[str, str | int | bool]
                 ) -> Dict[str, str | int | bool]:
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
    query: str = CharField(max_length=255)
    vector: bool = BooleanField(default=False)
    hybrid: bool = BooleanField(default=False)
    k: int = IntegerField(default=5)

    def validate(self, attrs: Dict[str, str | int | bool]
                 ) -> Dict[str, str | int | bool]:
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
    dataset: Dict[str, list] = DictField(allow_empty=False,
                                         child=(ListField(allow_empty=False)))
    vector: bool = BooleanField(default=False)
    hybrid: bool = BooleanField(default=False)
    k: int = IntegerField(default=5)

    def validate(self, attrs: Dict[str, str | int | bool]
                 ) -> Dict[str, str | int | bool | dict]:
        errors: dict = defaultdict()
        if attrs.get('vector') is True and attrs.get('hybrid') is True:
            errors['hybrid-vector'] = [
                "must use only one flag ['vector' | 'hybrid']"]
        if attrs.get('dataset').get('rag_questions') is None:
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
    query: str = CharField(max_length=255)
    vector: bool = BooleanField(default=False)
    hybrid: bool = BooleanField(default=False)
    k: int = IntegerField(default=5)

    def validate(self, attrs: Dict[str, str | int | bool]
                 ) -> Dict[str, str | int | bool]:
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
    search_results: List[MinimalSearchResults] = ListField(allow_empty=False,
                                                           child=DictField())
    k: int = IntegerField(default=5)

    def validate(self, attrs: Dict[str, str | int | bool]
                 ) -> Dict[str, int | List[MinimalSearchResults]]:
        errors: dict = defaultdict()
        search_res: list = attrs.get('search_results')
        k: int = attrs.get('k')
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
