from setuptools import setup, find_packages

setup(
    name='scirex_fno_example',
    version='1.0.0',
    packages=find_packages(),
    install_requires=[
        'torch>=2.0.0',
        'numpy>=1.24.0',
        'matplotlib>=3.7.0',
    ],
    python_requires='>=3.8',
)