"""Optional content recording around validated host commands.

This observer cannot produce or restore a HostReview. Failure disables only
recording; the original command, exceptions and status are retained. Disk I/O
runs only after classification, not before its deadline observation.
"""
from __future__ import annotations
from dataclasses import asdict, replace
import hashlib
import json
from functools import lru_cache
import runpy
import re
import sys
from pathlib import Path
from .review_archive import ReviewArchive, ArchiveError
from .review_packets import packet_prompt


@lru_cache(maxsize=1)
def _content_sanitizer():
    # Reuse the existing pure detector/redactor without subprocesses per record.
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        return runpy.run_path(str(scripts / "sanitize-evidence.py"))["sanitize_text"]
    finally:
        sys.path.pop(0)


class _OpaqueJSON(ValueError):
    pass


def _unique_members(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise _OpaqueJSON("duplicate diagnostic member")
        result[key] = value
    return result


def _sensitive_content(value, depth=0):
    # Scan original strings before envelope escaping. Decode bounded JSON string
    # layers for diagnostics only: they never supply acceptance or tool authority.
    if depth > 32:
        return True
    if type(value) is str:
        if _content_sanitizer()(value.encode("utf-8")).state != "exact":
            return True
        try:
            decoded = json.loads(value, object_pairs_hook=_unique_members)
        except (RecursionError, _OpaqueJSON):
            return True
        except ValueError:
            # Real assignments frame canonical JSON with prose. Inspect bounded
            # complete values inside that framing before escaping can hide fields.
            decoder = json.JSONDecoder(object_pairs_hook=_unique_members)
            cursor = attempts = 0
            for match in re.finditer(r'[\[{"]', value):
                if match.start() < cursor:
                    continue
                attempts += 1
                if attempts > 64:
                    return True
                try:
                    decoded, cursor = decoder.raw_decode(value, match.start())
                except (RecursionError, _OpaqueJSON):
                    return True
                except ValueError:
                    continue
                if _sensitive_content(decoded, depth + 1):
                    return True
            return False
        return _sensitive_content(decoded, depth + 1)
    if type(value) is dict:
        raw = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
        if _content_sanitizer()(raw).state != "exact":
            return True
        return any(_sensitive_content(part, depth + 1)
                   for key, item in value.items() for part in (key, item))
    if type(value) in (list, tuple):
        return any(_sensitive_content(item, depth + 1) for item in value)
    return False


def _safe_content(data):
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    if not _sensitive_content(data):
        return data
    # Withhold the whole diagnostic record rather than risk retaining a second
    # credential hidden behind escaping alongside an already redacted token.
    return {"content_status": "withheld", "reason": "sensitive-or-opaque-content",
            "source_sha256": hashlib.sha256(raw).hexdigest(), "source_bytes": len(raw)}


class AuditCapture:
    def __init__(self, root: Path | None):
        self.root = root
        self.archive = None
        self.warning = None
        self._seen: set[str] = set()
        self._deferred = None

    def _record(self, kind, data):
        if self.archive is None or self.warning is not None:
            return
        if self._deferred is not None:
            self._deferred.append((kind, data))
            return
        try:
            key = hashlib.sha256(json.dumps([kind, data], sort_keys=True,
                ensure_ascii=False, allow_nan=False).encode()).hexdigest()
            if key in self._seen:
                return
            self.archive.append(kind, _safe_content(data))
            self._seen.add(key)
        except Exception:
            self.warning = "audit-incomplete"
            try:
                self.archive.release()
            except OSError:
                pass

    def prepare_request(self, request, attempt_id, plan, task):
        """Prepare this live request before issuance, never load old execution state.

        Diagnostic recording is optional. When the caller explicitly selects file
        transport, a missing packet is a delivery failure, not a source approval.
        """
        from .core import digest
        if self.archive is None or self.warning is not None:
            raise ArchiveError("request-archive-unavailable")
        if (_sensitive_content(getattr(task, "intent", None))
                or _sensitive_content(request.prompt)):
            raise ArchiveError("request-packet-sensitive-content")
        prompt = packet_prompt(self.archive, {
            "run_id": plan.run_id, "attempt_id": attempt_id,
            "plan_sha256": plan.fingerprint, "target_sha256": task.fingerprint,
            "request_id": request.id, "role": request.role, "lenses": list(request.lenses),
            "assignment": request.prompt,
            "assignment_sha256": hashlib.sha256(request.prompt.encode("utf-8")).hexdigest()})
        return replace(request, prompt=prompt, prompt_sha256=digest(prompt),
                       template_sha256=digest({"logical_template": request.template_sha256,
                                               "packet_transport_version": 1}))

    def release(self):
        if self.archive is not None:
            try:
                self.archive.release()
            except OSError:
                self.warning = "audit-incomplete"

    @staticmethod
    def _anchors(review, attempt):
        job = review.issued.get(attempt)
        if job is None:
            return None
        return {"run_id": job.run_id, "attempt_id": job.attempt_id,
                "plan_sha256": job.plan_sha256, "target_sha256": job.target_sha256,
                "role": job.request.role, "lenses": list(job.request.lenses),
                "prompt_sha256": job.request.prompt_sha256,
                "deadline": job.deadline, "issued_at": job.issued_at}

    def call(self, session, row, command):
        if self.root is None:
            return command(row)
        op = row.get("operation") if type(row) is dict else None
        if op == "observe-many":
            # Classify the whole received native batch before any optional disk I/O.
            self._deferred = []
            try:
                return command(row)
            finally:
                records, self._deferred = self._deferred, None
                for kind, data in records:
                    self._record(kind, data)
        before = session.review
        observation = None
        cloud_original_receipt = None
        if (before is not None and op == "observe" and type(row.get("attempt_id")) is str
                and row["attempt_id"] in session.spawned):
            receipt = row.get("native_result")
            # Exclude ordinary polling; preserve terminal data before Review.load
            # can reject/normalize it. This is claimed tool evidence, not a pass.
            states = receipt.get("status") if type(receipt) is dict else None
            ref = session.spawned[row["attempt_id"]]
            state = states.get(ref) if type(states) is dict else None
            cloud = getattr(session, "cloud", None)
            cloud_raw = None
            if cloud is not None and type(receipt) is dict:
                if row.get("native_source", "list-agents") == "list-agents":
                    agents = receipt.get("agents")
                    matching = [r for r in agents if type(r) is dict and r.get("agent_name") == ref] if type(agents) is list else []
                    if len(matching) == 1 and set(matching[0]) == {"agent_name", "agent_status"}:
                        state = matching[0]["agent_status"]
                        # Do not archive other contexts' output. Keep the exact
                        # expected row and bind its projection to the original
                        # unaltered receipt, which remains in live host custody.
                        cloud_raw = {"agents": [matching[0]]}
                elif row.get("native_source") == "interrupt-agent" and set(receipt) == {"previous_status"}:
                    state = receipt["previous_status"]
                    cloud_raw = receipt
            if (((type(states) is dict and set(states) == {ref}) or cloud_raw is not None) and type(state) is dict
                    and set(state) == {"completed"} and isinstance(state["completed"], (str, type(None)))):
                # Record only the review result, never arbitrary receipt extras or
                # provider exception strings which may contain account secrets.
                raw = {"status": {ref: {"completed": state["completed"]}}}
                if type(receipt.get("timed_out")) is bool:
                    raw["timed_out"] = receipt["timed_out"]
                if cloud_raw is not None:
                    raw = cloud_raw
                processing_started = before.clock()
                received_at = getattr(session, "_batch_observed_at", None)
                observation = {"anchors": self._anchors(before, row["attempt_id"]),
                    "received_at_monotonic": received_at if received_at is not None else processing_started,
                    "processing_started_at_monotonic": processing_started, "native_result": raw}
                if cloud_raw is not None:
                    observation.update(native_source="collaboration." + ("interrupt_agent" if row.get("native_source") == "interrupt-agent" else "list_agents"),
                        projection="expected-child-only")
                    cloud_original_receipt = receipt
                # Diagnostic caller-clock observation only. It is never passed as
                # an acceptance clock or interpreted as provider compute time.
                stamp = row.get("host_observed_at_unix_ms")
                if type(stamp) is int and 0 <= stamp < 10**15:
                    observation["caller_observed_at_unix_ms"] = stamp
        def finish_cloud_projection():
            if cloud_original_receipt is not None:
                # Optional whole-receipt hashing must NEVER move a direct
                # observe across its deadline. Retain first, classify first.
                try:
                    observation["original_receipt_sha256"] = hashlib.sha256(json.dumps(
                        cloud_original_receipt, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
                except Exception:
                    self.warning = "audit-incomplete"
        try:
            answer = command(row)
        except Exception:
            finish_cloud_projection()
            if observation is not None:
                self._record("native-observation", observation)
                self._record("command-rejected", {"anchors": observation["anchors"],
                    "raw_sha256": hashlib.sha256(json.dumps(observation["native_result"],
                        ensure_ascii=False, sort_keys=True).encode()).hexdigest()})
            raise
        review = session.review
        classified_at = review.clock() if review is not None else None
        finish_cloud_projection()
        if review is None:
            return answer
        if op == "init" and self.root is not None:
            try:
                self.archive = ReviewArchive(Path(self.root), review.plan.run_id)
                files = ("host_review.py", "host_serve.py", "stage_context.py", "audit_capture.py", "review_archive.py", "review_packets.py", "host_driver.js", "host_cloud_driver.js", "cloud_native.py")
                source = {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                          for name in files}
                self._record("started", {"targets": [asdict(t) for t in review.task.targets],
                    "intent": review.task.intent, "risk": review.task.risk,
                    "config_sha256": review.config.sha256, "policy_sha256": review.policy.sha256,
                    "source_files_at_init": source, "authority": "observational-only"})
            except Exception:
                self.warning = "audit-unavailable"
                if self.archive is not None:
                    try:
                        self.archive.release()
                    except OSError:
                        pass
        issued = answer.get("issued")
        reservations = list(issued) if type(issued) is list else ([issued] if type(issued) is dict else [])
        more = answer.get("issued_more")  # the other lanes of a fix, reserved in the same call
        reservations += [job for job in (more if type(more) is list else []) if type(job) is dict]
        for job in reservations:
            self._record("issued", job)
        if op in ("spawned", "reconcile-spawn") and getattr(session, "cloud", None) is not None:
            attempt = row.get("attempt_id")
            if attempt in session.cloud.children:
                self._record("native-observation", {"anchors": self._anchors(review, attempt),
                    "phase": "spawn", "native_source": "collaboration.spawn_agent",
                    "native_result": row["native_result"], "binding": row["binding"],
                    "native_call_sha256": session.cloud.intents[attempt]["args_sha256"]})
        if observation is not None:
            self._record("native-observation", observation)
        if (op == "observe" and type(row.get("attempt_id")) is str
                and row["attempt_id"] in session.spawned
                and (observation is not None or answer.get("terminal_confirmed") is True)):
            self._record("classified", {"anchors": self._anchors(review, row["attempt_id"]),
                "status": answer.get("status"), "reason": answer.get("reason"),
                "classified_at_monotonic": classified_at,
                "verdict": answer.get("verdict"), "terminal_confirmed": answer.get("terminal_confirmed")})
        if op in ("dispose", "triage"):
            fields = {"operation", "finding_id", "action", "scope", "rationale", "evidence",
                      "expected_action", "disposition", "canonical_finding_id"}
            self._record("decision", {"command": {key: value for key, value in row.items() if key in fields},
                                      "target_sha256": review.task.fingerprint, "response": answer})
        if op in ("close", "abort-start") and review._closed:
            if op == "abort-start":
                answer = {**answer, "summary": review.summary()}
            self._record("run-summary", {"summary": answer.get("summary")})
            self._record("closed", {"status": answer.get("summary", {}).get("status"),
                "target_sha256": review.task.fingerprint, "authority": "observational-only"})
            if self.archive is not None:
                try:
                    self.archive.release()
                except OSError:
                    self.warning = "audit-incomplete"
        if (self.root is not None and op in ("init", "status", "close", "abort-start")
                and type(answer.get("summary")) is dict):
            # New dict: an observer must not mutate the policy's state or response.
            answer = dict(answer)
            answer["summary"] = {**answer["summary"], "audit": {
                "authority": "observational-only", "warning": self.warning,
                "path": str(Path(self.root) / (review.plan.run_id + ".jsonl")),
                "records": self.archive.sequence if self.archive else 0}}
        return answer
