from setuptools import setup, find_packages

setup(
    name="mini-transformer",
    version="1.2.1",
    author="Padil",
    description="A lightweight Transformer language model built 100% from scratch in pure NumPy with DeepSeek-R1 GRPO Reinforcement Learning, Agentic Tool-Use (ReAct), YaRN Long-Context Extension, Multi-Head Latent Attention (MLA), and Tiled FlashAttention-2.",
    long_description=open("README.md", "r", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    packages=find_packages(include=["mini_transformer*"]),
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.20.0",
    ],
    entry_points={
        "console_scripts": [
            "mini-transformer-chat = mini_transformer.chat:main",
            "mini-transformer-server = mini_transformer.server:main",
            "mini-transformer-serve = mini_transformer.server:main",
        ],
    },
    extras_require={
        "test": ["pytest>=7.0.0"],
        "analysis": ["pandas>=1.3.0", "matplotlib>=3.4.0"],
    },
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
