"""Download open-source packages and build (docstring, function) pairs.

Repositories are split, not functions: every number in the README comes from
packages the model never saw during training or tuning.
"""

import re
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

from codefind.parse import Function, parse_repo

DATA = Path(__file__).resolve().parent.parent / "data"

TRAIN = """django pandas scipy scikit-learn sympy networkx matplotlib sqlalchemy numpy statsmodels
bokeh dask distributed xarray astropy nltk gensim tornado twisted salt ansible-core sphinx pip
setuptools jinja2 werkzeug aiohttp boto3 botocore pillow ipython notebook jupyter-server pytest
hypothesis mypy pylint black cryptography paramiko fabric kombu peewee mongoengine pymongo redis
elasticsearch docker kubernetes keras transformers datasets accelerate torch-geometric gym plotly
altair seaborn scikit-image opencv-contrib-python-headless imageio moviepy biopython geopandas
shapely pyproj luigi prefect apache-airflow-core great-expectations mlflow ray wandb streamlit
gradio nibabel mne librosa music21 pymc arviz zarr h5py tables joblib""".split()
DEV = "marshmallow httpx bottle loguru invoke tqdm".split()
TEST = "flask requests click scrapy celery rich pydantic fastapi starlette nox".split()


def fetch(name: str) -> Path | None:
    """Unpack a package's wheel. Nothing in it is ever imported or run."""
    target = DATA / name
    if target.exists():
        return target
    wheels = DATA / "wheels" / name
    result = subprocess.run(
        [sys.executable, "-m", "pip", "download", "-q", "--no-deps", "--only-binary=:all:",
         "-d", str(wheels), name], capture_output=True, text=True)
    files = list(wheels.glob("*.whl"))
    if result.returncode or not files:
        print(f"skipped {name}", file=sys.stderr)
        return None
    with zipfile.ZipFile(files[0]) as z:
        z.extractall(target, [n for n in z.namelist() if n.endswith(".py")])
    return target


def functions(name: str) -> list[Function]:
    root = fetch(name)
    if root is None:
        return []
    return [f for f in parse_repo(root) if not re.search(r"(^|/)(tests?|testing|_vendor|[^/]+\.data)/|test_", f.path)]


def summary(doc: str) -> str:
    """First sentence of a docstring, which reads most like a search query."""
    paragraph = " ".join(doc.strip().split("\n\n")[0].split())
    return re.split(r"(?<=[.!?])\s", paragraph)[0]


def queries(fns: list[Function]) -> list[tuple[str, int]]:
    """(query, index of the right function), skipping vague or repeated docstrings."""
    texts = [summary(f.doc) if f.doc else "" for f in fns]
    seen = Counter(texts)
    return [(t, i) for i, t in enumerate(texts)
            if t.isascii() and 4 <= len(t.split()) <= 30 and seen[t] == 1]
