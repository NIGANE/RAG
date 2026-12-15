RUN = uv run python3 -m src
K = --k 10
query = "What is the return type annotation for the \
		_apply_matches function in vLLM's multimodal \
		processing module?"
chunk_size = --max_chunk_size 2000
moulinette = ./moulinette-ubuntu


runserver:
	$(RUN) runserver

evaluate:
	$(RUN) evaluate \
	--student_search_results_path  data/output/dataset_docs_public.json \
	--dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json \
	$(K)

answer_dataset:
	$(RUN) answer_dataset \
	--student_search_results_path "data/output/dataset_code_public.json" \
	--save_directory "data/output/answer_dataset_code_public.json"


search_dataset_code:
	$(RUN) search_dataset \
	--dataset_path data/datasets/UnansweredQuestions/dataset_code_public.json \
	$(K) \
	--save_directory data/output/dataset_code_public.json 


search_dataset_docs:
	$(RUN) search_dataset \
	--dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
	$(K) \
	--save_directory data/output/dataset_docs_public.json 

search:
	$(RUN) search \
	$(query) \
	$(K)

index:
	$(RUN) index $(chunk_size)

answer:
	$(RUN) answer \
	$(query) \
	$(K) 

clean:
	@rm -rf src/__pycache__
	@rm -rf src/*/__pycache__
	@rm -rf .mypy_cache

clean-all: clean
	@rm -rf data/process 
	@rm -rf data/output
# 	@rm -rf .venv

test:
	$(RUN) test.py

moul:
# 	$(MAKE) clean-all
	$(MAKE) index
	$(MAKE) search_dataset_code
	$(MAKE) search_dataset_docs


m_code:
	$(moulinette) evaluate_student_search_results \
		data/output/dataset_code_public.json \
		data/datasets/AnsweredQuestions/dataset_code_public.json \
		$(K)
m_docs:
	$(moulinette) evaluate_student_search_results \
		data/output/dataset_docs_public.json \
		data/datasets/AnsweredQuestions/dataset_docs_public.json \
		$(K)

lint:
	flake8 . && mypy . --warn-return-any \
	--warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs \
	--check-untyped-defs

ev:
	$(MAKE) evaluate