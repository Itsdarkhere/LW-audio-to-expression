"""Setup script for lightweight-audio-to-expression"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text(encoding="utf-8") if readme_file.exists() else ""

setup(
    name="lightweight-audio-to-expression",
    version="0.1.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Train lightweight audio-to-blendshape models via knowledge distillation",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/lightweight-audio-to-expression",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Multimedia :: Sound/Audio :: Speech",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "torchaudio>=2.0.0",
        "numpy>=1.24.0",
        "librosa>=0.10.0",
        "soundfile>=0.12.0",
        "tensorboard>=2.13.0",
        "tqdm>=4.65.0",
        "scipy>=1.10.0",
        "pandas>=2.0.0",
        "pyyaml>=6.0",
        "coremltools>=7.0",
        "openai>=1.0.0",
        "requests>=2.31.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "scikit-learn>=1.3.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "wandb>=0.15.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "a2e-generate-data=scripts.generate_tts_data:main",
            "a2e-preprocess=scripts.preprocess_audio:main",
            "a2e-train=scripts.train:main",
            "a2e-export=scripts.export_model:main",
            "a2e-evaluate=scripts.evaluate:main",
        ],
    },
)
