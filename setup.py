from setuptools import setup, find_packages

setup(
    name="exomamba",
    version="0.1.0",
    description="World-model-based exoplanet transit detection with Mamba and uncertainty quantification",
    author="Pratik Priyanshu",
    author_email="pratikpriyanshu12345@gmail.com",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scipy>=1.10.0",
        "scikit-learn>=1.3.0",
        "lightkurve>=2.4.0",
        "astropy>=5.3.0",
        "astroquery>=0.4.6",
        "h5py>=3.9.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "pyyaml>=6.0.0",
        "tqdm>=4.65.0",
    ],
)
