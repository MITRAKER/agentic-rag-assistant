import importlib
import os

import rag_assistant


def test_onnxruntime_telemetry_is_off_unless_you_turn_it_on(monkeypatch):
    monkeypatch.delenv("ORT_DISABLE_TELEMETRY", raising=False)
    importlib.reload(rag_assistant)
    assert os.environ["ORT_DISABLE_TELEMETRY"] == "1"

    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", "0")
    importlib.reload(rag_assistant)
    assert os.environ["ORT_DISABLE_TELEMETRY"] == "0"
