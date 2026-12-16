from src.models import StudentSearchResults
from src.datatype import BM25Index
from src.chunker import MinimalSource, Error
from typing import List, Tuple, Dict, Optional, Any
from collections import Counter
from pathlib import Path
import pickle
import math
import json
import os
from src.chunker import Chunker
from pydantic import ValidationError
from functools import lru_cache


class Indexer():
    """Builds, stores, loads, and searches a BM25 index over document
    chunks."""
    def __init__(self, dest: str = 'data/process') -> None:
        """Initialize the indexer with its storage directory and default
        filenames.

        Args:
            dest: Directory used to store the BM25 index and dataset files.
            If a file path is provided, its parent directory becomes
            the destination and its filename is used for both dataset files.
        """

        self.tokens: List[List[str]] = []
        self.chunks: List[Tuple[MinimalSource, str]] = []
        self.res_file_name: str = "bm25_index.pkl"
        self.dataset_file: str = 'dataset_public.json'
        self.dataset_answer_file: str = "answer_dataset_public.json"
        self.dest: Path = Path(dest)
        self.t_freq: List[Dict[str, int]] = []
        self.doc_freq: Dict[str, int] = {}
        self.len: Tuple[List[int], float] = ([], 0.0)
        self.idfre: Dict[str, float] = {}
        self.last_resolved: List[MinimalSource] = []
        self.export: BM25Index
        self.dataset_search: StudentSearchResults
        if (self.dest.suffix):
            file: str = self.dest.name
            self.dest = self.dest.parent
            self.dataset_file = self.dataset_answer_file = file

    def index_file_founded(self, vector: bool = False) -> bool:
        """Check whether a valid, up-to-date BM25 index file exists.

        Args:
            vector: Whether the index must also contain embeddings.

        Returns:
            True if the index exists, passes validation, and matches the
            current source file modification time; otherwise, False.
        """
        path = self.dest / self.res_file_name
        if not path.exists():
            return False
        try:
            loads: Any = Chunker.load(str(path))
            obj: BM25Index = BM25Index.model_validate(loads)
            if vector and obj.embedding is None:
                return False
        except ValidationError:
            return False
        source = self.dest / Chunker.exported_format
        if not source.exists():
            return False
        return obj.mtime_index_file == Chunker.get_file_mtime(str(source))

    def split(self, src: str) -> List[str]:
        """Tokenize text into lowercase terms, handling numbers and uppercase
        word boundaries.

        Args:
            src: Text to tokenize.

        Returns:
            A list of extracted tokens.
        """
        res: List[str] = []
        buffer: List[str] = []
        src = str(src).strip()
        term: List[str] = []
        num = False
        for i, e in enumerate(src):
            if (e.isalnum()):
                if e.isnumeric():
                    if (buffer and not num and i > 0
                            and not src[i - 1].isnumeric()):
                        res.append("".join(buffer))
                        buffer = []
                    term.append(e.lower())
                    buffer.append(str(e))
                    num = True
                    if i == len(src) - 1 and buffer:
                        res.append("".join(buffer))
                    continue
                if (num):
                    num = False
                    if (buffer):
                        res.append("".join(buffer))
                    buffer = []
                if e.isupper():
                    term.append(e.lower())
                    if buffer and i > 0 and src[i - 1].islower():
                        res.append("".join(buffer))
                        buffer = []
                    buffer.append(e.lower())
                else:
                    term.append(e.lower())
                    buffer.append(e.lower())
                if (i == len(src) - 1):
                    if (buffer):
                        res.append("".join(buffer))
            else:
                if (buffer):
                    res.append("".join(buffer))
                if (term and "".join(term) not in res):
                    res.append("".join(term).lower())
                term = []
                buffer = []
        if (term and "".join(term) not in res):
            res.append("".join(term).lower())
        return res

    @lru_cache(maxsize=20)
    def search(self, query: str,
               k1: float = 1.5, b: float = 0.75) -> List[Tuple[float, int]]:
        """Rank indexed documents using the BM25 scoring algorithm.

        Args:
            query: Search query.
            k1: Controls term-frequency saturation.
            b: Controls document-length normalization.

        Returns:
            Documents with positive BM25 scores, represented as (score, index)
            tuples in descending score order.
        """
        query_tokens: List[str] = self.split(query)
        scores = [0.0] * len(self.export.term_freqs)

        for id, tf_dict in enumerate(self.export.term_freqs):
            dl = self.export.doc_lens[id]
            d_score = 0.0
            for token in query_tokens:
                if token not in self.export.idf:
                    continue

                tf = tf_dict.get(token, 0)
                if tf == 0:
                    continue

                idf_val = self.export.idf[token]
                numerator = tf * (k1 + 1.0)
                denominator = (
                    tf + k1 * (1.0 - b + b * (dl / self.export.avg_dl)))

                d_score += idf_val * (numerator / denominator)
            scores[id] = d_score
        res: List[Tuple[float, int]] = [
            (scores[i], i) for i in range(len(scores)) if scores[i] > 0.0
            ]
        res.sort(key=lambda x: x[0], reverse=True)
        return res

    def cache_clear(self) -> None:
        """Clear the cached results of the search method."""
        self.search.cache_clear()

    # def term_frequency(self, src: List[List[str]]) -> List[Dict[str, int]]:
    #     res: List[Dict[str, int]] = []
    #     for ch in src:
    #         res.append(self.fr(ch))
    #     return res

    # def fr(self, src: List[str]) -> Dict[str, int]:
    #     res: Dict[str, int] = {}
    #     for e in src:
    #         cn: int = 0
    #         if (e in res.keys()):
    #             continue
    #         for bf in src:
    #             if bf == e:
    #                 cn += 1
    #         res[e] = cn
    #     return res

    # def lenth(self, src: List[List[str]]) -> Tuple[List[int], float]:
    #     return (
    #         [len(doc) for doc in src],
    #         sum([len(doc) for doc in src]) / len(src)
    #         )

    # def doc_frequency(self, src: List[List[str]]) -> Dict[str, int]:
    #     res: Dict[str, int] = {}
    #     for doc in src:
    #         for w in doc:
    #             if w in res.keys():
    #                 continue
    #             res[w] = sum([1 for e in src if w in e])
    #     return res

    def fr(self, src: List[str]) -> Dict[str, int]:
        """Calculate the frequency of each token in a document.

        Args:
            src: List of tokens.

        Returns:
            A dictionary mapping each token to its occurrence count.
        """
        return dict(Counter(src))

    def term_frequency(self, src: List[List[str]]) -> List[Dict[str, int]]:
        """Calculate token frequencies for each document.

        Args:
            src: Tokenized documents.

        Returns:
            A list of dictionaries mapping tokens to their occurrence counts.
        """
        return [dict(Counter(doc)) for doc in src]

    def doc_frequency(self, src: List[List[str]]) -> Dict[str, int]:
        """Calculate the number of documents containing each token.

        Args:
            src: Tokenized documents.

        Returns:
            A dictionary mapping each token to its document frequency.
        """
        df: Counter = Counter()
        for doc in src:
            df.update(set(doc))
        return dict(df)

    def lenth(self, src: List[List[str]]) -> Tuple[List[int], float]:
        """Calculate document lengths and their average length.

        Args:
            src: Tokenized documents.

        Returns:
            A tuple containing the list of document lengths and their average.
            Returns 0.0 as the average when the input is empty.
        """
        lens = [len(doc) for doc in src]
        return lens, (sum(lens) / len(lens) if lens else 0.0)

    def idf(self, fq: Dict[str, int], size: int) -> Dict[str, float]:
        """Calculate inverse document frequency values using BM25 smoothing.

        Args:
            fq: Mapping of tokens to their document frequencies.
            size: Total number of documents.

        Returns:
            A dictionary mapping each token to its non-negative IDF value.
        """
        idf: Dict[str, float] = {}
        for w, f in fq.items():
            val = math.log(1.0 + (size - f + 0.5) / (f + 0.5))
            idf[w] = max(0.0, val)
        return idf

    def save(self) -> Path:
        """Serialize and save the current BM25 index.

        Returns:
            Path to the saved index file.
        """
        try:
            os.makedirs(self.dest, exist_ok=True)
            with open(self.dest / self.res_file_name, "wb") as f:
                pickle.dump(self.export, f)
        except Exception as e:
            raise Error(f"{e}")
        else:
            return self.dest / self.res_file_name

    def save_dataset(self) -> Path:
        """Serialize and save the current search dataset as JSON.

        Returns:
            Path to the saved dataset file.
        """
        try:
            os.makedirs(self.dest, exist_ok=True)

            with open(self.dest / self.dataset_file, 'w') as f:
                json.dump(
                    self.dataset_search.model_dump(),
                    f,
                    indent=2
                    )
        except Exception as e:
            raise Error(e)
        else:
            return self.dest / self.dataset_file

    def load(self, dest: Path) -> Optional[BM25Index]:
        """Load a previously saved BM25 index.

        Args:
            dest: Directory containing the index file.

        Returns:
            The loaded BM25 index, or None if the file does not exist.
        """
        if (not (dest / self.res_file_name).exists()):
            return None

        try:
            with open(dest / self.res_file_name, "rb") as f:
                self.export = pickle.load(f)
                return self.export
        except Exception as e:
            raise Error(e)

    def fetch_query_chunks(self, sc: List[Tuple[float, int]], k: int = 5
                           ) -> List[MinimalSource]:
        """Resolve ranked search results into their corresponding source
        chunks.

        Args:
            sc: Ranked results represented as (score, chunk index) tuples.
            k: Maximum number of chunks to retrieve.

        Returns:
            The selected source chunks, also stored in last_resolved.
        """
        ret = []
        self.last_resolved = []
        if len(sc) <= k:
            ret = sc
        else:
            ret = [sc[i] for i in range(0, k)]
        for _, id in ret:
            source = self.export.chunks[id]
            self.last_resolved.append(source)
        return self.last_resolved
