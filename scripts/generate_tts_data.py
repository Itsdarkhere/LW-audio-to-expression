#!/usr/bin/env python3
"""
Generate training audio using OpenAI TTS API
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


def generate_script_text(language: str, num_sentences: int = 100) -> list:
    """
    Generate phonetically balanced sentences using GPT-4

    Args:
        language: Language code (en, es, fr, de, ja)
        num_sentences: Number of sentences to generate

    Returns:
        List of sentences
    """
    client = OpenAI()

    prompt = f"""
    Generate {num_sentences} phonetically balanced sentences in {language} language
    that cover all common phonemes. The sentences should be:
    - Natural and conversational
    - 10-20 words each
    - Mix of statements (60%), questions (20%), and exclamations (20%)
    - Include various emotions: neutral, happy, sad, excited
    - Diverse in content: daily conversation, narratives, descriptions

    Return ONLY the sentences, one per line, no numbering or extra formatting.
    """

    response = client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.8,
    )

    text = response.choices[0].message.content
    sentences = [s.strip() for s in text.split('\n') if s.strip()]

    return sentences


def generate_audio_from_text(
    text: str,
    voice: str,
    output_path: str,
    model: str = "tts-1-hd"
):
    """
    Generate audio from text using OpenAI TTS

    Args:
        text: Text to synthesize
        voice: Voice name (alloy, echo, fable, onyx, nova, shimmer)
        output_path: Path to save audio file
        model: TTS model (tts-1 or tts-1-hd)
    """
    client = OpenAI()

    response = client.audio.speech.create(
        model=model,
        voice=voice,
        input=text,
        response_format="wav"
    )

    response.stream_to_file(output_path)


def main():
    parser = argparse.ArgumentParser(description="Generate TTS training data")
    parser.add_argument("--config", default="configs/config.yaml", help="Config file")
    parser.add_argument("--output-dir", default="data/raw/audio", help="Output directory")
    parser.add_argument("--num-sentences", type=int, default=100, help="Sentences per language")
    parser.add_argument("--generate-scripts", action="store_true", help="Generate new scripts")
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

    logger.info(f"Generating audio for {len(languages)} languages")
    logger.info(f"Voices: {voices}")

    # Generate for each voice and language
    for speaker_type, voice_name in voices.items():
        logger.info(f"\n=== Generating for {speaker_type} voice: {voice_name} ===")

        for lang in languages:
            logger.info(f"\nLanguage: {lang}")

            # Generate or load scripts
            script_dir = Path("data/scripts")
            script_dir.mkdir(parents=True, exist_ok=True)
            script_file = script_dir / f"{lang}_{speaker_type}_scripts.txt"

            if args.generate_scripts or not script_file.exists():
                logger.info(f"Generating scripts for {lang}...")
                sentences = generate_script_text(lang, args.num_sentences)

                # Save scripts
                with open(script_file, 'w', encoding='utf-8') as f:
                    f.write('\n'.join(sentences))

                logger.info(f"Saved {len(sentences)} sentences to {script_file}")
            else:
                logger.info(f"Loading existing scripts from {script_file}")
                with open(script_file, 'r', encoding='utf-8') as f:
                    sentences = [line.strip() for line in f if line.strip()]

            # Generate audio for each sentence
            lang_dir = output_dir / speaker_type / lang
            lang_dir.mkdir(parents=True, exist_ok=True)

            for idx, sentence in enumerate(tqdm(sentences, desc=f"Generating {lang} audio")):
                output_path = lang_dir / f"{lang}_{speaker_type}_{idx:04d}.wav"

                # Skip if already exists
                if output_path.exists():
                    continue

                try:
                    generate_audio_from_text(
                        text=sentence,
                        voice=voice_name,
                        output_path=str(output_path),
                        model=model
                    )
                except Exception as e:
                    logger.error(f"Error generating audio for sentence {idx}: {e}")

            logger.info(f"Generated {len(sentences)} audio files in {lang_dir}")

    logger.info("\n=== Audio generation complete! ===")
    logger.info(f"Total audio files saved to: {output_dir}")


if __name__ == "__main__":
    main()
