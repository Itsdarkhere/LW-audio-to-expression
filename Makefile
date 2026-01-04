# Makefile for lightweight-audio-to-expression

.PHONY: help install setup clean test train export

help:
	@echo "Available commands:"
	@echo "  make install        - Install dependencies"
	@echo "  make setup          - Set up project directories"
	@echo "  make generate-data  - Generate training audio with OpenAI TTS"
	@echo "  make preprocess     - Preprocess audio to mel spectrograms"
	@echo "  make train          - Train the model"
	@echo "  make export         - Export model to CoreML"
	@echo "  make evaluate       - Evaluate trained model"
	@echo "  make clean          - Clean generated files"
	@echo "  make test           - Run tests"

install:
	pip install -r requirements.txt

setup:
	mkdir -p data/{raw/audio,processed/audio,audio2face_outputs,scripts}
	mkdir -p models/checkpoints
	mkdir -p logs
	mkdir -p outputs/evaluation
	@echo "Project directories created"

generate-data:
	python scripts/generate_tts_data.py \
		--config configs/config.yaml \
		--num-sentences 100 \
		--generate-scripts

preprocess:
	python scripts/preprocess_audio.py --config configs/config.yaml

train:
	python scripts/train.py --config configs/config.yaml

export:
	python scripts/export_model.py \
		--checkpoint models/checkpoints/best_model.pth \
		--output models/Audio2Face_lightweight.mlpackage \
		--test

evaluate:
	python scripts/evaluate.py \
		--checkpoint models/checkpoints/best_model.pth \
		--visualize

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf build/ dist/

test:
	pytest tests/ -v

tensorboard:
	tensorboard --logdir logs/

# Streaming mode commands
generate-word-data:
	python scripts/generate_word_chunks.py \
		--config configs/streaming_config.yaml \
		--num-sentences 50 \
		--use-existing-scripts

train-streaming:
	python scripts/train_streaming.py --config configs/streaming_config.yaml

export-streaming:
	python scripts/export_model.py \
		--checkpoint models/checkpoints/streaming/best_model.pth \
		--output models/Audio2Face_streaming.mlpackage \
		--config configs/streaming_config.yaml

test-streaming:
	python examples/realtime_api_example.py

# Quick pipeline (for demo)
pipeline: setup generate-data preprocess train export evaluate
	@echo "Complete pipeline finished!"

# Streaming pipeline
pipeline-streaming: setup generate-word-data preprocess train-streaming export-streaming
	@echo "Streaming pipeline finished!"
