## BUGS:
 - bug on Indexer [split]
    ### test:
    "HELLOworld" -> "helloworld" ("hello", "world")

## look for:
 - idf formula components
 - bm25 fomula components
 - counter

 ## To-do:
 - modify the programe to accept 2000 as max_chunk_size and accept anything under it
 - achieve 80% on docs and 50% on code
 - handle degenerate inputs (empty query, nonsensical query, k=0, missing files, malformed JSON)
 - handle command line interface errors
