.PHONY: install data train evaluate tune test lint api bot

install:
	pip install -r requirements-dev.lock && pip install --no-deps -e .
data:
	python scripts/build_dataset.py
train:
	python scripts/train.py
evaluate: train
	python scripts/evaluate.py
tune:
	python scripts/evaluate.py --tune
test:
	pytest
lint:
	ruff check . && ruff format --check .
api:
	uvicorn --factory scamshield.api:create_app --reload
bot:
	python -m scamshield.bot
