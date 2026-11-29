"""The web chat (`rag serve`): a FastAPI app that streams answers and the agent's steps.

Needs the `web` extra: pip install "rag-assistant[web]".
"""

from rag_assistant.web.app import create_app
from rag_assistant.web.assistant import Assistant, open_assistant

__all__ = ("Assistant", "create_app", "open_assistant")
