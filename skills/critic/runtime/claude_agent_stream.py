"""Compatibility exports for the shared Claude stream parser."""
from pathlib import Path
import sys

_shared = str(Path(__file__).resolve().parents[3] / "scripts")
if _shared not in sys.path:
    sys.path.insert(0, _shared)
from agent_transport.claude_agent_stream import (  # noqa: E402,F401
    AgentStreamError, AgentStreamParser, parse_agent_stream, _decode,
)
