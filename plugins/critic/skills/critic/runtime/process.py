"""Compatibility import for the shared owned-process implementation."""
import sys
from pathlib import Path

_scripts = str(Path(__file__).resolve().parents[3] / 'scripts')
if _scripts not in sys.path:
    sys.path.insert(0, _scripts)
from agent_transport import process as _implementation

# Keep module identity for existing callers and diagnostic/test patch points.
sys.modules[__name__] = _implementation
