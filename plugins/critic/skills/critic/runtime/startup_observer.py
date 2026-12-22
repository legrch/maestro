"""Compatibility API for the shared original-process identity observer."""
import ctypes
import os
import sys
from .core import ContractError
from . import process_group  # Installs the shared scripts import path.
from agent_transport import process_identity as _shared

REVISION = _shared.REVISION
_BSDInfo = _shared._BSDInfo
StartupGroup = _shared.StartupGroup


def validate(identity):
    try:
        return _shared.validate(identity)
    except ValueError as error:
        raise ContractError(str(error)) from None


def capture():
    return _shared.capture(observer_factory=StartupGroup)


def observe(identity, *, observer=None, group_probe=None):
    validate(identity)
    return _shared.observe(identity, observer=observer, group_probe=group_probe)
