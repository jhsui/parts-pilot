import pytest

from app.config import ROOT
from app.retrieval import BM25Index, load_chunks, tokenize


@pytest.fixture(scope="module")
def index():
    return BM25Index(load_chunks(ROOT / "data" / "docs"))


def test_chunks_have_section_ids():
    ids = {c.id for c in load_chunks(ROOT / "data" / "docs")}
    assert "warranty#coverage" in ids
    assert "noise_and_vibration#grinding" in ids
    assert all("#" in i for i in ids)


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("The rotors are warping") == ["rotor", "warp"]
    assert tokenize("brakes") == tokenize("brake") == tokenize("braking")


# The assistant sees the top 3 results, so that is what we test.
@pytest.mark.parametrize("query,expected", [
    ("my rotors warped, is that covered by warranty", "warranty#rotor-warping-claims"),
    ("grinding noise when braking", "noise_and_vibration#grinding"),
    ("can I return pads I already installed", "returns#installed-parts"),
    ("is shipping free", "shipping#shipping-cost"),
    ("ceramic or semi-metallic for towing", "fitment_help#pad-materials"),
    ("steering wheel shakes when I brake", "noise_and_vibration#vibration-or-pulsation"),
])
def test_expected_section_in_top_3(index, query, expected):
    assert expected in [r.chunk.id for r in index.search(query, top_k=3)]


def test_no_match_returns_nothing(index):
    assert index.search("xylophone") == []


# Known limitations: keyword search only matches words that appear in the documents.
# These tests document the failures; strict=True makes them fail loudly if a change
# (such as adding embeddings or synonyms) fixes them, so the README can be updated.
@pytest.mark.xfail(reason="No synonyms: 'squeaky' never matches 'squealing'", strict=True)
def test_synonym_squeaky(index):
    ids = [r.chunk.id for r in index.search("squeaky brakes", top_k=3)]
    assert "noise_and_vibration#squealing" in ids


@pytest.mark.xfail(reason="'break in' vs 'bedding-in': procedure section never says 'break'",
                   strict=True)
def test_synonym_break_in(index):
    ids = [r.chunk.id for r in index.search("how do I break in new pads", top_k=3)]
    assert "break_in#procedure" in ids
