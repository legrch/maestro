"""Compatibility import for shared owned-group observation."""
import sys
from pathlib import Path

_scripts = str(Path(__file__).resolve().parents[3] / 'scripts')
if _scripts not in sys.path:
    sys.path.insert(0, _scripts)
from agent_transport import process_group as _implementation

sys.modules[__name__] = _implementation
