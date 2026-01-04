#!/usr/bin/env python3
"""
Generate word-level audio chunks using OpenAI TTS
Simulates OpenAI Realtime API behavior (word-by-word streaming)
"""

import os
import sys
from pathlib import Path
from openai import OpenAI
from tqdm import tqdm
import yaml
import argparse
import logging

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def split_into_words(text: str) -> list:
    """Split text into words, preserving punctuation"""
    import re
    # Split on whitespace but keep punctuation with words
    words = re.findall(r'\S+', text)
    return words


def generate_word_audio(
    word: str,
    voice: str,
    output_path: str,
    model: str = "tts-1-hd"
):
    """
    Generate audio for a single word

    Args:
        word: Word to synthesize
        voice: Voice name (onyx, nova, etc.)
        output_path: Path to save audio
        model: TTS model
    """
    client = OpenAI()

    response = client.audio.speech.create(
        model=model,
        voice=voice,
        input=word,
        response_format="wav"
    )

    response.stream_to_file(output_path)


def process_sentences_to_words(
    sentences: list,
    voice: str,
    output_dir: Path,
    model: str = "tts-1-hd"
):
    """
    Process sentences into word-level audio files

    Args:
        sentences: List of sentences
        voice: Voice name
        output_dir: Output directory
        model: TTS model
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    word_count = 0

    for sent_idx, sentence in enumerate(tqdm(sentences, desc="Processing sentences")):
        words = split_into_words(sentence)

        for word_idx, word in enumerate(words):
            # Create filename: sentence_word_text
            filename = f"s{sent_idx:04d}_w{word_idx:02d}_{word.replace('/', '_')}.wav"
            output_path = output_dir / filename

            # Skip if exists
            if output_path.exists():
                continue

            try:
                generate_word_audio(word, voice, str(output_path), model)
                word_count += 1
            except Exception as e:
                logger.error(f"Error generating audio for '{word}': {e}")

    logger.info(f"Generated {word_count} word-level audio files")


def main():
    parser = argparse.ArgumentParser(description="Generate word-level TTS data")
    parser.add_argument("--config", default="configs/streaming_config.yaml", help="Config file")
    parser.add_argument("--output-dir", default="data/raw/audio_words", help="Output directory")
    parser.add_argument("--num-sentences", type=int, default=50, help="Sentences per language")
    parser.add_argument("--use-existing-scripts", action="store_true", help="Use existing script files")
    args = parser.parse_args()

    # Load config
    with open(args.config) as f:
        config = yaml.safe_load(f)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get voice configuration
    voices = config['openai']['voices']
    languages = config['openai']['languages']
    model = config['openai'].get('model', 'tts-1-hd')

    logger.info(f"Generating WORD-LEVEL audio for {len(languages)} languages")
    logger.info(f"Voices: {voices}")
    logger.info("This simulates OpenAI Realtime API behavior!")

    # Generate for each voice and language
    for speaker_type, voice_name in voices.items():
        logger.info(f"\n=== Generating for {speaker_type} voice: {voice_name} ===")

        for lang in languages:
            logger.info(f"\nLanguage: {lang}")

            # Load or generate scripts
            script_dir = Path("data/scripts")
            script_file = script_dir / f"{lang}_{speaker_type}_scripts.txt"

            if args.use_existing_scripts and script_file.exists():
                logger.info(f"Loading existing scripts from {script_file}")
                with open(script_file, 'r', encoding='utf-8') as f:
                    sentences = [line.strip() for line in f if line.strip()]
            else:
                logger.info(f"Using generate_tts_data.py to create scripts first!")
                logger.info(f"Run: python scripts/generate_tts_data.py --num-sentences {args.num_sentences}")
                continue

            # Generate word-level audio
            lang_dir = output_dir / speaker_type / lang
            process_sentences_to_words(
                sentences[:args.num_sentences],
                voice_name,
                lang_dir,
                model
            )

            logger.info(f"Word-level audio saved to {lang_dir}")

    logger.info("\n=== Word-level audio generation complete! ===")
    logger.info(f"Output directory: {output_dir}")
    logger.info("\nNext steps:")
    logger.info("1. Process these audio files through Audio2Face-3D")
    logger.info("2. Run: python scripts/preprocess_audio.py --input-dir data/raw/audio_words")
    logger.info("3. Train: python scripts/train_streaming.py")


if __name__ == "__main__":
    main()
