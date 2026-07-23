from setuptools import setup, find_packages

setup(
    name='flashrt_kernels',
    version='0.1.0',
    packages=find_packages(),
    python_requires=">=3.12",
    install_requires=[
        "torch>=2.8"
    ],
)
