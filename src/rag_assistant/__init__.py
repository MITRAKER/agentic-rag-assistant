"""Agentic RAG knowledge assistant."""

import os

# onnxruntime runs the local embedding and reranking models (through fastembed),
# and importing qdrant-client imports it too. Its usage telemetry is on by default
# (in version 1.32, at least): importing it writes a device ID under ~/.cache/Microsoft,
# and it can send usage events to Microsoft. Nothing should leave your machine that
# you didn't ask to send, so telemetry is off here unless ORT_DISABLE_TELEMETRY is
# already set (to 0, say, to allow it).
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")

__version__ = "0.2.0"
