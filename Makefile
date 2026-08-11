.PHONY: install test train pretrain serve lint clean docker-train docker-serve

# ──────────────────────────────────────────────
# Setup
# ──────────────────────────────────────────────

install:
	pip install -e ".[full]"

install-dev:
	pip install -e ".[dev]"
	pre-commit install

# ──────────────────────────────────────────────
# Training
# ──────────────────────────────────────────────

train:
	python train.py

train-small:
	python train.py model=medvit_small training.batch_size=64

train-distributed:
	torchrun --nproc_per_node=4 train.py training=distributed

pretrain-mae:
	python pretrain.py training=pretrain_mae

pretrain-byol:
	python pretrain.py training=pretrain_contrastive

# ──────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────

evaluate:
	python evaluate.py model.checkpoint=outputs/best_model.pt

# ──────────────────────────────────────────────
# Serving
# ──────────────────────────────────────────────

serve:
	python serve.py --checkpoint outputs/best_model.pt

# ──────────────────────────────────────────────
# Data
# ──────────────────────────────────────────────

download-data:
	python scripts/download_datasets.py --all

download-pathmnist:
	python scripts/download_datasets.py --dataset pathmnist

list-datasets:
	python scripts/download_datasets.py --list

# ──────────────────────────────────────────────
# Development
# ──────────────────────────────────────────────

test:
	pytest tests/ -v

test-models:
	pytest tests/test_models.py -v

test-fast:
	pytest tests/ -v -m "not slow and not gpu"

lint:
	ruff check medvision/ tests/
	ruff format --check medvision/ tests/

format:
	ruff format medvision/ tests/

clean:
	rm -rf outputs/ wandb/ runs/ __pycache__
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

# ──────────────────────────────────────────────
# Docker
# ──────────────────────────────────────────────

docker-train:
	docker build -f docker/Dockerfile.train -t medvision:train .

docker-serve:
	docker build -f docker/Dockerfile.serve -t medvision:serve .

docker-run-serve:
	docker run -p 8000:8000 medvision:serve
