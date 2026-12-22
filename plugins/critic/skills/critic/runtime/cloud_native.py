"""Codex Cloud receipt binding, not a scheduler or a second Critic engine.

The trusted calling host supplies ORIGINAL collaboration tool results. Mailbox
wakes and interrupt acknowledgements are never close receipts. Only the actually
observed list_agents completed envelope is qualified here; other states remain
unknown until the host documents and qualifies their terminal semantics.
"""
from __future__ import annotations

import re

from .core import digest, require, text

SURFACE = "codex-cloud-v1"
PATH = re.compile(r"/[^/\s\x00-\x1f\x7f]+(?:/[^/\s\x00-\x1f\x7f]+)*\Z")
TASK = re.compile(r"[a-z][a-z0-9_]{0,79}\Z")


class CloudBinding:
    def __init__(self, root: str):
        require(type(root) is str and len(root) <= 512 and PATH.fullmatch(root)
                and not any(part in (".", "..") for part in root.split("/")), "invalid Cloud native parent")
        self.root = root
        self.intents: dict[str, dict] = {}
        self.original_spawns: dict[str, dict] = {}
        self.children: dict[str, str] = {}
        self.terminals: dict[str, str] = {}
        self.conflicts: set[str] = set()
        self.missing_contexts: set[str] = set()

    @staticmethod
    def listing(receipt: dict) -> list:
        require(type(receipt) is dict and set(receipt) == {"agents"}
                and type(receipt["agents"]) is list and len(receipt["agents"]) <= 512,
                "Cloud terminal evidence needs original list_agents result")
        rows = receipt["agents"]
        require(all(type(row) is dict and set(row) == {"agent_name", "agent_status"}
                    and type(row["agent_name"]) is str for row in rows), "invalid Cloud agent listing")
        names = [row["agent_name"] for row in rows]
        require(len(names) == len(set(names)), "duplicate Cloud native child")
        return rows

    def prepare(self, job, reservation: dict, args: dict) -> None:
        """Freeze one call after EXISTING Maestro admission, before handoff.

        A claim receipt is trusted-parent evidence, not a bearer capability or
        provider attestation. The ledger still owns admission and reservations.
        """
        require(type(reservation) is dict and reservation.get("status") == "claimed"
                and reservation.get("launch") == "authorized", "Cloud needs an admitted Maestro claim")
        claim = reservation.get("claim")
        route = job.request.route
        require(type(claim) is dict and type(claim.get("adaptive_request")) is dict
                and type(claim.get("adaptive_state")) is dict and route is not None
                and claim.get("model") == route.model and claim.get("effort") == route.effort
                and claim.get("host") == "codex" and claim.get("state") == "active"
                and claim.get("adaptive_request", {}).get("kind") == "review"
                and claim["adaptive_request"].get("review_role") == job.request.role
                and claim["adaptive_request"].get("context") == "fresh"
                and claim["adaptive_request"].get("permission_mode") == "read-only"
                and claim["adaptive_request"].get("permission_basis") == "instruction-scoped"
                and claim["adaptive_request"].get("nested_fanout") is False
                and claim.get("adaptive_state", {}).get("thread_open") is True,
                "Cloud claim differs from issued review")
        key = claim.get("dispatch_key")
        require(type(key) is str and re.fullmatch(r"[0-9a-f]{64}", key), "invalid Cloud reservation identity")
        require(type(args) is dict and set(args) == {"task_name", "fork_turns", "model", "reasoning_effort", "message"}
                and type(args["task_name"]) is str and TASK.fullmatch(args["task_name"])
                and args["fork_turns"] == "none" and args["model"] == route.model
                and args["reasoning_effort"] == route.effort and args["message"] == job.request.prompt,
                "Cloud call differs from issued review")
        native_ref = text(self.root + "/" + args["task_name"], "Cloud native reference", 300)
        intent = {"reservation": key, "args_sha256": digest(args),
                  "native_ref": native_ref,
                  "run_id": job.run_id, "plan_sha256": job.plan_sha256,
                  "target_sha256": job.target_sha256}
        if job.attempt_id in self.intents:
            require(self.intents[job.attempt_id] == intent, "Cloud dispatch intent changed")
            return
        require(key not in {v["reservation"] for v in self.intents.values()}, "Cloud reservation already used")
        require(intent["native_ref"] not in {v["native_ref"] for v in self.intents.values()}, "Cloud task name already used")
        self.intents[job.attempt_id] = intent

    def spawned(self, attempt: str, receipt: dict) -> str:
        require(attempt in self.intents, "Cloud spawn has no original dispatch intent")
        require(type(receipt) is dict and set(receipt) == {"task_name"}
                and receipt["task_name"] == self.intents[attempt]["native_ref"],
                "Cloud spawn receipt differs from original call")
        if attempt in self.original_spawns:
            require(receipt == self.original_spawns[attempt], "conflicting Cloud spawn receipt")
        self.original_spawns[attempt] = dict(receipt)
        self.children[attempt] = receipt["task_name"]
        return receipt["task_name"]

    def observe(self, attempt: str, receipt: dict, *, source: str = "list-agents"):
        require(attempt in self.children, "Cloud child was not recorded")
        require(attempt not in self.conflicts, "conflicting Cloud terminal evidence")
        if source == "interrupt-agent":
            require(type(receipt) is dict and set(receipt) == {"previous_status"}, "invalid Cloud interrupt receipt")
            # A pre-request status never supplies a qualified final result.
            # Preserve an earlier list result without interpreting this receipt.
            return None if attempt in self.terminals else "running"
        else:
            require(source == "list-agents", "Cloud terminal evidence needs original list_agents result")
            rows = self.listing(receipt)
            state = next((row["agent_status"] for row in rows
                          if row["agent_name"] == self.children[attempt]), "not_found")
        terminal = type(state) is dict and set(state) == {"completed"} and (
            type(state["completed"]) is str or state["completed"] is None)
        if terminal:
            fingerprint = digest(state)
            if attempt in self.terminals and self.terminals[attempt] != fingerprint:
                self.conflicts.add(attempt)
                require(False, "conflicting Cloud terminal evidence")
            self.terminals[attempt] = fingerprint
            self.missing_contexts.discard(attempt)
            return state
        if state == "not_found" and attempt in self.terminals:
            # Absence (including a filtered listing) is not a second result or
            # retirement. Preserve the ORIGINAL terminal assessment, and keep
            # the native lifecycle and capacity unknown/held.
            self.missing_contexts.add(attempt)
            return None
        if attempt in self.terminals:
            self.conflicts.add(attempt)
            require(False, "Cloud context changed after terminal observation")
        # Do not guess failure/cancellation envelope semantics from local Codex.
        return "not_found" if state == "not_found" else "running"

    def lifecycle(self) -> dict:
        return {"surface": SURFACE, "retirement": "unobservable", "capacity": "held",
                "formal_acceptance": False, "contexts": [
                    {"attempt_id": a, "work": "terminal-observed" if a in self.terminals else "unknown",
                     "context": "unknown" if a in self.missing_contexts else "open",
                     "capacity": "held"} for a in self.children],
                "unknown_dispatches": sorted(set(self.intents) - set(self.children)),
                "conflicts": sorted(self.conflicts)}
