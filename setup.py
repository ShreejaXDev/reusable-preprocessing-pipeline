"""Packaging configuration for the preprocessing pipeline project."""

from setuptools import find_packages, setup


setup(
    name="preprocessing-pipeline-project",
    version="0.1.0",
    description="Reusable preprocessing pipeline for machine learning projects.",
    packages=find_packages(include=["src", "src.*"]),
    package_dir={"": "."},
    install_requires=[],
)
