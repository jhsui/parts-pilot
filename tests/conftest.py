"""Shared fixtures. Tests never call the real API: they use FakeClient below."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from app.config import ROOT
from app.data_prep import build_database
from app.tools import ToolBox


@pytest.fixture(scope="session")
def db_path(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("db") / "test.db"
    build_database(ROOT / "data" / "raw", path)
    return path


@pytest.fixture(scope="session")
def toolbox(db_path) -> ToolBox:
    return ToolBox(db_path, ROOT / "data" / "docs")


# ---- a stand-in for anthropic.Anthropic ------------------------------------

def text_block(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def tool_use_block(name: str, input: Dict[str, Any], id: str = "toolu_1") -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", name=name, input=input, id=id)


def make_response(content: List[Any], stop_reason: str) -> SimpleNamespace:
    return SimpleNamespace(
        content=content, stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=100, output_tokens=20),
    )


def json_response(data: Dict[str, Any]) -> SimpleNamespace:
    return make_response([text_block(json.dumps(data))], "end_turn")


class FakeClient:
    """Returns scripted responses in order and records every request."""

    def __init__(self, responses: List[SimpleNamespace]):
        self._responses = list(responses)
        self.requests: List[Dict[str, Any]] = []
        self.messages = self  # so client.messages.create(...) works

    def create(self, **kwargs: Any) -> SimpleNamespace:
        # Copy the message list: the assistant keeps appending to the same list.
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        if not self._responses:
            raise AssertionError("FakeClient ran out of scripted responses")
        return self._responses.pop(0)
