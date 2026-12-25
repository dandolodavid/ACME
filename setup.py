import re
from pathlib import Path

from setuptools import setup

HERE = Path(__file__).parent

setup(
    name='statwolfACME',
    # single source of the version: ACME/__init__.py
    version=re.search(r'__version__ = "(.+?)"', (HERE / 'ACME' / '__init__.py').read_text(encoding='utf-8')).group(1),
    description='ACME - Accelerated Model Explainability',
    long_description=(HERE / 'README.md').read_text(encoding='utf-8'),
    long_description_content_type='text/markdown',
    url='https://github.com/dandolodavid/ACME',
    author='Dandolo David',
    author_email='dandolodavid@gmail.com',
    license='BSD 4-clause',
    packages=['ACME'],
    python_requires='>=3.9',
    install_requires=['numpy', 'pandas', 'scipy', 'plotly > 4.0.0' ],

    classifiers=[
        'Development Status :: 5 - Production/Stable',
        'Intended Audience :: Science/Research',
        'Intended Audience :: Information Technology',
        'Intended Audience :: Legal Industry',
        'Intended Audience :: Manufacturing',
        'License :: OSI Approved :: BSD License',
        'Programming Language :: Python :: 3',
    ],
)
