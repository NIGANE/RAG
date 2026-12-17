RUN = uv run python3 -m src
K = --k 10
query = "What is the return type annotation for the \
		_apply_matches function in vLLM's multimodal \
		processing module?"
chunk_size = --max_chunk_size 2000
moulinette = ./moulinette-ubuntu
model = --model test_model

install:
	uv sync

run: index

runserver:
	$(RUN) runserver
debug:
	uv run python -m pdb -m src index

evaluate_docs:
	$(RUN) evaluate \
	--student_search_results_path  data/output/search_results/dataset_docs_public.json \
	--dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json \
	$(K)

evaluate_code:
	$(RUN) evaluate \
	--student_search_results_path  data/output/search_results/dataset_code_public.json \
	--dataset_path data/datasets/AnsweredQuestions/dataset_code_public.json \
	$(K)

answer_dataset_code:
	$(RUN) answer_dataset \
	--student_search_results_path "data/output/search_results/dataset_code_public.json" \
	--save_directory "data/output/search_results_and_answer/answer_dataset_code_public.json"

answer_dataset_docs:
	$(RUN) answer_dataset \
	--student_search_results_path "data/output/search_results/dataset_docs_public.json" \
	--save_directory "data/output/search_results_and_answer/answer_dataset_docs_public.json"


search_dataset_code:
	$(RUN) search_dataset \
	--dataset_path data/datasets/UnansweredQuestions/dataset_code_public.json \
	$(K) \
	--save_directory data/output/search_results/dataset_code_public.json 


search_dataset_docs:
	$(RUN) search_dataset \
	--dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
	$(K) \
	--save_directory data/output/search_results/dataset_docs_public.json 

search:
	$(RUN) search \
	$(query) \
	$(K)

index:
	$(RUN) index $(chunk_size)

answer:
	$(RUN) answer \
	$(query) \
	$(K) $(model)

clean:
	@rm -rf src/__pycache__
	@rm -rf src/*/__pycache__
	@rm -rf .mypy_cache

fclean: clean
	@rm -rf data/process 
	@rm -rf data/output
	@rm -rf .venv
	@rm -rf data/raw/*

search-all:
	$(MAKE) index
	$(MAKE) search_dataset_code
	$(MAKE) search_dataset_docs


m_code:
	$(moulinette) evaluate_student_search_results \
		data/output/search_results/dataset_code_public.json \
		data/datasets/AnsweredQuestions/dataset_code_public.json \
		$(K)
m_docs:
	$(moulinette) evaluate_student_search_results \
		data/output/search_results/dataset_docs_public.json \
		data/datasets/AnsweredQuestions/dataset_docs_public.json \
		$(K) $(chunk_size)

lint:
	flake8 .
	mypy . --warn-return-any \
	--warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs \
	--check-untyped-defs