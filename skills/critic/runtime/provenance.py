"""Bounded identity of loaded code objects, never provider attestation or later disk SHA."""
from __future__ import annotations
import hashlib
import inspect
import marshal
import sys
from types import CodeType

MODULES = ("provenance", "core", "closure", "telemetry", "host_policy", "host_review", "host_serve", "cli", "runtime")

def _normalized(code):
    return code.replace(co_filename="<critic-loaded-code>", co_consts=tuple(
        _normalized(value) if isinstance(value, CodeType) else value for value in code.co_consts))

def loaded_implementation():
    parts = []
    for name in MODULES:
        module = sys.modules.get("runtime." + name)
        if module is None:
            continue
        for label, value in sorted(vars(module).items()):
            members = [(label, value)]
            if inspect.isclass(value) and value.__module__ == module.__name__:
                members = [(label + "." + key, member) for key, member in sorted(vars(value).items())]
            for key, member in members:
                if isinstance(member, (staticmethod, classmethod)):
                    member = member.__func__
                if isinstance(member, property):
                    member = member.fget
                if inspect.isfunction(member) and member.__module__ == module.__name__:
                    parts.append((name + "." + key, marshal.dumps(_normalized(member.__code__))))
    if not parts:
        raise ValueError("loaded implementation unavailable")
    digest = hashlib.sha256()
    for label, code in parts:
        digest.update(label.encode() + b"\0" + len(code).to_bytes(8, "big") + code)
    return {"implementation_sha256": digest.hexdigest(), "implementation_basis": "loaded-code-objects-v1"}

def run_provenance(registry_sha256):
    return {**loaded_implementation(), **({"model_registry_sha256": registry_sha256} if registry_sha256 else {})}
