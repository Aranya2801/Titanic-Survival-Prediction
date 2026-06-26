"""Package setup for Titanic AI Platform."""
from setuptools import setup, find_packages

setup(
    name="titanic-ai-platform",
    version="2.0.0",
    description="Research-grade Titanic AI Decision Intelligence Platform",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.11",
    install_requires=[
        "scikit-learn>=1.4.0",
        "numpy>=1.26.0",
        "pandas>=2.1.0",
        "xgboost>=2.0.0",
        "lightgbm>=4.1.0",
        "fastapi>=0.109.0",
        "streamlit>=1.31.0",
    ],
    entry_points={
        "console_scripts": [
            "titanic-pipeline=run_pipeline:main",
        ],
    },
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
