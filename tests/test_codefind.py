import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from codefind import Index
from codefind.bm25 import BM25
from codefind.encoder import Encoder, bag
from codefind.parse import parse_repo, parse_source
from codefind.text import tokenize
from codefind.web import create_app

SOURCE = '''class Client:
    @retry
    def fetch_page(self, url: str, timeout=5):
        """Download a web page."""
        return self.http.get(url, timeout=timeout).text

async def hash_password(password):
    return bcrypt.hash(password)

def parseJSONFile(path):
    with open(path) as f:
        return json.load(f)
'''


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "app.py").write_text(SOURCE)
    (tmp_path / "broken.py").write_text("def oops(:\n")
    (tmp_path / "venv").mkdir()
    (tmp_path / "venv" / "lib.py").write_text("def ignored(): pass")
    return tmp_path


def test_tokenize_splits_identifiers():
    assert tokenize("getHTTPResponses from_user_ids") == ["get", "http", "response", "user", "ids"]


def test_parse_names_lines_and_docstrings():
    fetch, hashed, parsed = parse_source(SOURCE, "app.py")
    assert (fetch.name, fetch.start, fetch.end) == ("Client.fetch_page", 3, 5)
    assert fetch.signature == "fetch_page(self, url: str, timeout=5)"
    assert fetch.doc == "Download a web page." and "Download" not in fetch.body
    assert "return self.http" in fetch.body
    assert hashed.name == "hash_password" and parsed.doc == ""


def test_parse_repo_skips_broken_and_vendored_files(repo):
    assert {f.path for f in parse_repo(repo)} == {"app.py"}


def test_bm25_prefers_rare_terms_and_handles_unknown_ones():
    bm25 = BM25([["common", "rare"], ["common"], ["common", "other"]])
    assert bm25.scores(["common", "rare"]).argmax() == 0
    assert not bm25.scores(["missing"]).any()


def test_encoder_round_trip(tmp_path):
    table = np.eye(3, dtype=np.float32)
    Encoder(["a", "b", "c"], np.ones(3), table, table).save(tmp_path / "m.npz")
    loaded = Encoder.load(tmp_path / "m.npz")
    sims = loaded.encode_queries([["a"]]) @ loaded.encode_code([["a"], ["b"], ["zzz"]]).T
    assert sims.ravel().tolist() == pytest.approx([1, 0, 0])


def test_gradients_match_finite_differences():
    sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
    from train import loss_and_grads

    rng = np.random.default_rng(0)
    vocab = {t: i for i, t in enumerate("abcde")}
    qb = bag([["a", "b"], ["c"], ["d", "a"]], vocab, np.ones(5)).astype(np.float64)
    cb = bag([["b"], ["c", "e"], ["d"]], vocab, np.ones(5)).astype(np.float64)
    q, c = rng.normal(size=(5, 4)), rng.normal(size=(5, 4))
    _, gq, gc = loss_and_grads(qb, cb, q, c, 0.5)
    for table, grad in ((q, gq), (c, gc)):
        for i in np.ndindex(table.shape):
            original, eps = table[i], 1e-5
            table[i] = original + eps
            up = loss_and_grads(qb, cb, q, c, 0.5)[0]
            table[i] = original - eps
            down = loss_and_grads(qb, cb, q, c, 0.5)[0]
            table[i] = original
            assert grad[i] == pytest.approx((up - down) / (2 * eps), abs=1e-5)


@pytest.mark.parametrize("query, expected", [
    ("download a website", "Client.fetch_page"),
    ("encrypt user passwords", "hash_password"),
    ("read a json file", "parseJSONFile"),
])
def test_search(repo, query, expected):
    hit = Index.from_repo(repo).search(query)[0]
    assert hit.function.name == expected
    assert hit.location.startswith("app.py:")


def test_empty_inputs(repo, tmp_path_factory):
    assert Index.from_repo(repo).search("???") == []
    with pytest.raises(ValueError):
        Index.from_repo(tmp_path_factory.mktemp("empty"))


def test_web(repo):
    client = TestClient(create_app(Index.from_repo(repo)))
    assert "codefind" in client.get("/").text
    assert client.get("/api/search", params={"q": "json", "k": 1}).json()[0]["name"] == "parseJSONFile"
    assert client.get("/api/search", params={"q": "x", "k": 0}).status_code == 422
