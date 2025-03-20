build:
	docker build -t betterman-stitching-project .
refmt:
	black . && isort .
download_lora_model:
	curl -L -o lora.zip "https://drive.google.com/uc?export=download&id=1wTXKCMS2Vd5PjTc1WqfnRRNzKHX9T8Ru"
	unzip lora.zip
	rm lora.zip
download_data:
	curl -L -o data.zip https://huggingface.co/datasets/code-search-net/code_search_net/resolve/main/data/python.zip
	unzip data.zip
	mv "python/final/jsonl" "data"
	rm data.zip python_dedupe_definitions_v2.pkl python_licenses.pkl
download_base_model:
	uv run src/preprocess/download_base_model.py
embed_text:
	uv run src/preprocess/embed_text.py
run_streamlit:
	docker run \
	--env-file .env \
	--mount type=bind,src=$(CURDIR)/models/,dst=/home/models/ \
	--mount type=bind,src=$(CURDIR)/data/,dst=/home/data/ \
	-itp 8501:8501 betterman-stitching-project \
	uv run streamlit run src/streamlit_app.py
