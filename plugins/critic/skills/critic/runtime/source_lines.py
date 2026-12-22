"""Exact LF citation windows without retaining a string for every source line."""
from __future__ import annotations

import codecs
from collections.abc import Sequence
import time


class SourceLines(Sequence[str]):
    """Keep exact UTF-8 bytes and a sparse LF index; decode only requested lines."""
    __slots__ = ('_data', '_checkpoints', '_length')
    BLOCK_BYTES = 65536

    def __init__(self, data, *, deadline=None):
        if type(data) is not bytes:
            raise TypeError('source must be immutable bytes')
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError('source read deadline exhausted')
        decoder = codecs.getincrementaldecoder('utf-8')()
        checkpoints = [(0, 0)]
        count, last_offset = 0, 0
        for offset in range(0, len(data), self.BLOCK_BYTES):
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError('source read deadline exhausted')
            block = data[offset:offset+self.BLOCK_BYTES]
            decoder.decode(block, final=offset+len(block) == len(data))
            count += block.count(b'\n')
            last = block.rfind(b'\n')
            if last >= 0:
                last_offset = offset+last+1
            checkpoints.append((count, last_offset))
        self._data = data
        self._checkpoints = tuple(checkpoints)
        self._length = count + (not data.endswith(b'\n'))

    def __len__(self):
        return self._length

    def _window(self, start, stop):
        if start >= stop:
            return []
        current, offset = 0, 0
        for line, position in self._checkpoints:
            if line > start:
                break
            current, offset = line, position
        while current < start:
            offset = self._data.find(b'\n', offset)+1
            current += 1
        result = []
        for _ in range(start, stop):
            end = self._data.find(b'\n', offset)
            if end < 0:
                end = len(self._data)
            result.append(self._data[offset:end].decode('utf-8'))
            offset = end+1
        return result

    def __iter__(self):
        offset = 0
        for _ in range(len(self)):
            end = self._data.find(b'\n', offset)
            if end < 0:
                end = len(self._data)
            yield self._data[offset:end].decode('utf-8')
            offset = end+1

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, stop, step = index.indices(len(self))
            if step > 0:
                return self._window(start, stop)[::step]
            return self._window(stop+1, start+1)[::-1][::(-step)]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return self._window(index,index+1)[0]
