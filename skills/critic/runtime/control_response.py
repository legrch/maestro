"""Bounded live-pipe responses; immutable evidence stays in this Session's memory."""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from hashlib import sha256

from .core import require

# Paging: the native driver reads each frame with write_stdin max_output_tokens=12000, so a frame
# is at most 12000 bytes and a document travels in chunks of 5000 characters. Paging a large
# message limits nothing, so it stays.
FRAME_BYTES = 12000
CHUNK_CHARS = 5000
# Memory guards (owner decision 2026-12-05: no review-size limits). They bound the in-process
# documents of one Session far above any real evidence and fail explicitly, never by eviction.
# host_driver.js repeats these numbers for its own cache; tests/no-output-caps-test.py keeps them equal.
MAX_DOCUMENT_CHARS = 64 * 1024 * 1024
MAX_CACHE_CHARS = 256 * 1024 * 1024
MAX_DOCUMENTS = 256


def wire(value):
    # ASCII chunks have deterministic character/byte boundaries on both hosts.
    return json.dumps(value, ensure_ascii=True, separators=(',', ':'), sort_keys=True)


@dataclass
class Document:
    text: str
    descriptor: dict
    read: set[int] = field(default_factory=set)
    acknowledged: bool = False


class Responses:
    def __init__(self):
        self.documents = {}
        self.identities = {}
        self.characters = 0

    @property
    def pending(self):
        return any(not item.acknowledged for item in self.documents.values())

    def _room(self, size, count=None):
        """Whether one more document of `size` characters fits once the acknowledged ones are counted out.

        A document the driver has fully read and acknowledged is only kept so an identical later
        response can reuse its reference. It is never owed again, so it must not use up the guards:
        capacity is measured over documents still owed, and the oldest acknowledged ones are
        released when a new document needs their space. Nothing owed is ever evicted."""
        owed = [item for item in self.documents.values() if not item.acknowledged]
        return (size <= MAX_DOCUMENT_CHARS and len(owed) < MAX_DOCUMENTS
                and sum(len(item.text) for item in owed) + size <= MAX_CACHE_CHARS)

    def _make_room(self, size, pinned=frozenset()):
        """Release acknowledged documents, oldest first, until a document of `size` fits the guards.

        `pinned` ids are referenced by the response being built and are never released: the
        driver reads them right after this document, so dropping one would leave a dangling reference."""
        for ident in [i for i, item in self.documents.items() if item.acknowledged and i not in pinned]:
            if (len(self.documents) < MAX_DOCUMENTS and self.characters + size <= MAX_CACHE_CHARS):
                break
            item = self.documents.pop(ident)
            self.characters -= len(item.text)
            for fingerprint in [f for f, i in self.identities.items() if i == ident]:
                del self.identities[fingerprint]
        return self._room(size)

    def fits(self, value):
        """Whether encode(value) can be delivered: inline, or paged into this Session's cache.

        Mirrors encode/put without storing anything, so a caller can decline before it issues
        work whose response could not be delivered. Capacity is the only way a large response fails.
        """
        data = wire(value)
        if len(data) <= FRAME_BYTES:
            return True
        if sha256(data.encode('ascii')).hexdigest() in self.identities:
            return True
        return self._room(len(data))

    def put(self, value, pinned=frozenset()):
        data = wire(value)
        fingerprint = sha256(data.encode('ascii')).hexdigest()
        prior = self.identities.get(fingerprint)
        if prior is not None:
            return dict(self.documents[prior].descriptor)
        require(self._make_room(len(data), pinned), 'bounded-response-capacity-exceeded')
        ident = uuid.uuid4().hex
        descriptor = {'id':ident, 'characters':len(data), 'parts':(len(data)+CHUNK_CHARS-1)//CHUNK_CHARS}
        self.documents[ident] = Document(data, descriptor)
        self.identities[fingerprint] = ident
        self.characters += len(data)
        return dict(descriptor)

    def encode(self, value):
        # Protect only the added finding stage where possible; source context
        # admission remains upstream and never gains a paging bypass.
        result = dict(value)
        summary = result.get('summary')
        referenced = set()  # documents this response points at; paging the next one must not release them
        if type(summary) is dict:
            summary = dict(summary)
            result['summary'] = summary
            for key in ('verification', 'finding_closure'):
                if key in summary and len(wire(summary[key])) > CHUNK_CHARS:
                    descriptor = self.put(summary[key], frozenset(referenced))
                    referenced.add(descriptor['id'])
                    summary[key] = {'bounded_json':descriptor}
        if len(wire(result)) > FRAME_BYTES:
            result = {'bounded_response':self.put(result, frozenset(referenced))}
        require(len(wire(result)) <= FRAME_BYTES, 'bounded-response-frame-exceeded')
        return result

    def command(self, row):
        require(type(row) is dict, 'invalid response operation')
        op = row.get('operation')
        require(op in ('response-read', 'response-ack'), 'invalid response operation')
        ident = row.get('id')
        require(type(ident) is str and ident in self.documents, 'unknown response reference')
        item = self.documents[ident]
        if op == 'response-ack':
            require(set(row) == {'operation', 'id'} and len(item.read) == item.descriptor['parts'],
                    'response evidence is incomplete')
            item.acknowledged = True
            return {'acknowledged':ident}
        index = row.get('index')
        require(set(row) == {'operation', 'id', 'index'} and type(index) is int
                and 0 <= index < item.descriptor['parts'], 'invalid response chunk index')
        item.read.add(index)
        result = {**item.descriptor, 'index':index,
                  'text':item.text[index*CHUNK_CHARS:(index+1)*CHUNK_CHARS]}
        require(len(wire(result)) <= FRAME_BYTES, 'bounded-response-frame-exceeded')
        return result
