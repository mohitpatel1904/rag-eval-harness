import joblib
import pytest

from harness.config import ROOT, load_config


@pytest.fixture(scope="module")
def chunks():
    cfg = load_config()
    return joblib.load(ROOT / cfg["paths"]["chunks"])


def test_row_count(chunks):
    assert len(chunks) == 820


def test_columns(chunks):
    for col in ["number", "title", "start", "end", "text", "chunk_id", "embedding"]:
        assert col in chunks.columns


def test_embedding_dims_equal(chunks):
    dims = chunks["embedding"].map(len)
    assert dims.nunique() == 1
    assert dims.iloc[0] == 1024  # bge-m3


def test_no_empty_text(chunks):
    assert not chunks["text"].str.strip().eq("").any()


def test_chunk_ids_unique(chunks):
    assert chunks["chunk_id"].is_unique


def test_four_lectures(chunks):
    assert chunks["title"].nunique() == 4
