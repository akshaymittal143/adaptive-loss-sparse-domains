"""
Setup script for Adaptive Weighted Loss for Sequential Recommendations.

This script provides installation and setup functionality for the project.

Author: Akshay Mittal, Vinay Venkatesh
"""

from setuptools import setup, find_packages
import os

# Read the README file
def read_readme():
    with open("README.md", "r", encoding="utf-8") as fh:
        return fh.read()

# Read requirements
def read_requirements():
    with open("requirements.txt", "r", encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="adaptive-weighted-loss-recommendations",
    version="1.0.0",
    author="Akshay Mittal, Vinay Venkatesh",
    author_email="akshay.mittal@ieee.org, vinay.venkatesh@ieee.org",
    description="Adaptive Weighted Loss for Sequential Recommendations on Sparse Domains",
    long_description=read_readme(),
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/adaptive-weighted-loss-recommendations",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Information Analysis",
    ],
    python_requires=">=3.8",
    install_requires=read_requirements(),
    extras_require={
        "dev": [
            "pytest>=7.0.0",
            "black>=22.0.0",
            "flake8>=4.0.0",
            "mypy>=0.950",
        ],
        "notebooks": [
            "jupyter>=1.0.0",
            "matplotlib>=3.5.0",
            "seaborn>=0.11.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "adaptive-recommendations=main:main",
        ],
    },
    include_package_data=True,
    package_data={
        "": ["*.md", "*.txt", "*.yml", "*.yaml"],
    },
    keywords="recommendation-systems, sequential-modeling, transformer, deep-learning, pytorch",
    project_urls={
        "Bug Reports": "https://github.com/yourusername/adaptive-weighted-loss-recommendations/issues",
        "Source": "https://github.com/yourusername/adaptive-weighted-loss-recommendations",
        "Documentation": "https://github.com/yourusername/adaptive-weighted-loss-recommendations#readme",
    },
)
