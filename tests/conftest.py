"""Run tests against the small bundled sample, not a scraped knowledge base on disk."""
import os
import sys
from pathlib import Path

os.environ["RETRIEVER_KB_DIR"] = "off"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["LLM_SEARCH_MODEL"] = ""  # tests choose models explicitly

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _fresh_model_state():
    from src.model import UNAVAILABLE_MODELS
    UNAVAILABLE_MODELS.clear()
    yield
    UNAVAILABLE_MODELS.clear()
