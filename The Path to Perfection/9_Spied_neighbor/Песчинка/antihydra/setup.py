from setuptools import setup, find_packages

setup(
    name="antihydra-emdtd",
    version="0.1.0",
    author="Y. Lahtee",
    description="Единая Модель Дискретной Топологической Динамики",
    packages=find_packages(),
    install_requires=[
        "numpy>=1.21.0",
        "matplotlib>=3.5.0",
        "scipy>=1.7.0",
    ],
    python_requires=">=3.8",
)
