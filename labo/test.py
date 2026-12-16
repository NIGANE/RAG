from typing import List

TEST_STRINGS = [
    "initialize_shm_broadcast",
    "getHTTPResponseCode",
    "MAX_RETRY_COUNT = 5",
    "def run_validation(self, data=serializers.empty):",
    "src/rag/hybrid_search.py:142",
    "__global__ void vector_add(const float* A, float* C, int N)",
    "all-MiniLM-L6-v2",
    "vllm --gpu-memory-utilization 0.85 --max-model-len 8192",
    "if not query.strip() or top_k <= 0:",
    "raise serializers.ValidationError(dict(errors))",
    "192.168.1.10:8080/api/v1/search?q=bm25&k=3",
    "   ***   ---   ",
]

# Baseline expected tokens: lowercased, split on non-alphanumeric characters
EXPECTED_TOKENS = [
    ["initialize", "shm", "broadcast"],
    ["gethttpresponsecode"],
    ["max", "retry", "count", "5"],
    ["def", "run", "validation", "self", "data", "serializers", "empty"],
    ["src", "rag", "hybrid", "search", "py", "142"],
    ["global", "void", "vector", "add", "const", "float", "a",
     "float", "c", "int", "n"],
    ["all", "minilm", "l6", "v2"],
    ["vllm", "gpu", "memory", "utilization", "0", "85", "max",
     "model", "len", "8192"],
    ["if", "not", "query", "strip", "or", "top", "k", "0"],
    ["raise", "serializers", "validationerror", "dict", "errors"],
    ["192", "168", "1", "10", "8080", "api", "v1", "search", "q",
     "bm25", "k", "3"],
    [],
]


def split(src: str) -> List[str]:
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


# res = []
# for i, e in enumerate(TEST_STRINGS):
#     res.append(split(TEST_STRINGS[i]))
#     print(f"TEST: {i}", "OK" if res[i] == EXPECTED_TOKENS[i] else "KO",
#           f"TEST: '{TEST_STRINGS[i]}'")
#     print(F"{res[i]} EXPECTED: {EXPECTED_TOKENS[i]}")

var: str = ''
print('full' if var else 'empty')
print(var is None)
