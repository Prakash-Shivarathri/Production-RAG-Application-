"""Compatibility shim required to import `ragas`.

`ragas` (through at least 0.3.9) unconditionally imports
`langchain_community.chat_models.vertexai.ChatVertexAI` and
`langchain_community.llms.VertexAI` at module load time, even though neither
is used unless a caller explicitly asks for a VertexAI-backed LLM. Recent
`langchain-community` releases moved that integration into the separate
`langchain-google-vertexai` package, so the bare import now fails before
`ragas` can even be imported — see
https://github.com/vibrantlabsai/ragas/issues/2745.

This project never uses VertexAI (Gemini is accessed directly via
`google-genai`), so we inject harmless placeholder classes that satisfy the
import. This module must be imported before `ragas` anywhere in the codebase
— see app/evaluation/ragas_evaluator.py.
"""

import importlib
import sys
import types


class _UnsupportedVertexAI:
    """Import-time stand-in only; raises if anyone actually tries to use it."""

    def __init__(self, *args, **kwargs) -> None:
        raise RuntimeError(
            "VertexAI is not configured in this project — Gemini via google-genai "
            "is used instead. This class exists only to satisfy ragas's import."
        )


def ensure_vertexai_stub() -> None:
    try:
        import langchain_community.chat_models.vertexai  # noqa: F401

        return  # the real module is present; nothing to patch
    except ModuleNotFoundError:
        pass

    chat_models_pkg = importlib.import_module("langchain_community.chat_models")
    stub = types.ModuleType("langchain_community.chat_models.vertexai")
    stub.ChatVertexAI = _UnsupportedVertexAI
    sys.modules["langchain_community.chat_models.vertexai"] = stub
    chat_models_pkg.vertexai = stub

    llms_pkg = importlib.import_module("langchain_community.llms")
    if not hasattr(llms_pkg, "VertexAI"):
        llms_pkg.VertexAI = _UnsupportedVertexAI


ensure_vertexai_stub()
