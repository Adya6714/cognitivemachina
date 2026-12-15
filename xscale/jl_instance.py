"""JarvisLabs instance identity helpers (resume may allocate a new machine_id)."""
from __future__ import annotations

import json
import time
from typing import Any, Callable

READY_STATUSES = {"Running", "RUNNING", "running", "Active", "ACTIVE"}
PAUSED_STATUSES = {"Paused", "PAUSED", "paused"}


def parse_resume_json(stdout: str) -> dict[str, Any]:
    """Parse `jl resume ... --json` stdout into a dict. Fail closed on empty/invalid."""
    text = (stdout or "").strip()
    if not text:
        raise ValueError("Empty jl resume --json response")
    # Some CLIs wrap JSON in log lines; extract the first balanced {...} object
    if not text.startswith("{"):
        start = text.find("{")
        if start < 0:
            raise ValueError(f"No JSON object in jl resume output: {text[:200]!r}")
        depth = 0
        end = None
        for i, ch in enumerate(text[start:], start=start):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end = i
                    break
        if end is None:
            raise ValueError(f"Unbalanced JSON in jl resume output: {text[:200]!r}")
        text = text[start : end + 1]
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("jl resume JSON is not an object")
    return data


def extract_machine_id(payload: dict[str, Any]) -> int | None:
    for key in ("machine_id", "id", "new_machine_id", "instance_id"):
        if key in payload and payload[key] is not None:
            return int(payload[key])
    # Nested shapes
    for nest in ("instance", "machine", "data", "result"):
        inner = payload.get(nest)
        if isinstance(inner, dict):
            mid = extract_machine_id(inner)
            if mid is not None:
                return mid
    return None


def identity_fingerprint(inst: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": inst.get("name"),
        "storage_gb": float(inst["storage_gb"]) if inst.get("storage_gb") is not None else None,
        "region": inst.get("region"),
        "gpu_type": inst.get("gpu_type") or inst.get("gpu"),
    }


def is_legitimate_id_transition(
    before: dict[str, Any],
    after: dict[str, Any],
    *,
    old_id: int,
    new_id: int,
) -> tuple[bool, list[str]]:
    """Accept ID change only when continuity fields match (same logical instance)."""
    errs: list[str] = []
    if int(after.get("machine_id", -1)) != int(new_id):
        errs.append(f"after.machine_id {after.get('machine_id')} != claimed new_id {new_id}")
    b = identity_fingerprint(before)
    a = identity_fingerprint(after)
    # Name must match (strongest continuity signal for CM/CR instances)
    if b["name"] and a["name"] and b["name"] != a["name"]:
        errs.append(f"name mismatch across resume: {b['name']!r} -> {a['name']!r} (unrelated machine?)")
    if b["storage_gb"] is not None and a["storage_gb"] is not None and b["storage_gb"] != a["storage_gb"]:
        # Storage expand on resume is allowed if after >= before
        if a["storage_gb"] < b["storage_gb"]:
            errs.append(f"storage shrank {b['storage_gb']} -> {a['storage_gb']}")
    if b["region"] and a["region"] and b["region"] != a["region"]:
        errs.append(f"region mismatch: {b['region']!r} -> {a['region']!r}")
    if old_id == new_id:
        return True, errs  # no transition
    # When ID changes, require at least name continuity
    if not b["name"] or not a["name"]:
        errs.append("cannot validate ID transition without instance name continuity")
    return len(errs) == 0, errs


def wait_until_ready(
    machine_id: int,
    *,
    list_fn: Callable[[], list[dict[str, Any]]],
    timeout_s: float = 300.0,
    poll_s: float = 5.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Poll jl list until machine_id appears in a ready status."""
    deadline = time.time() + timeout_s
    last: dict[str, Any] | None = None
    while time.time() < deadline:
        rows = list_fn()
        for row in rows:
            if int(row.get("machine_id", -1)) == int(machine_id):
                last = row
                st = str(row.get("status") or "")
                if st in READY_STATUSES or st.lower() in {s.lower() for s in READY_STATUSES}:
                    return row
        sleep_fn(poll_s)
    raise TimeoutError(f"Instance {machine_id} not ready within {timeout_s}s; last={last}")


def wait_until_paused(
    machine_id: int,
    *,
    list_fn: Callable[[], list[dict[str, Any]]],
    timeout_s: float = 180.0,
    poll_s: float = 3.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    last: dict[str, Any] | None = None
    while time.time() < deadline:
        rows = list_fn()
        for row in rows:
            if int(row.get("machine_id", -1)) == int(machine_id):
                last = row
                st = str(row.get("status") or "")
                if st in PAUSED_STATUSES or st.lower() in {s.lower() for s in PAUSED_STATUSES}:
                    return row
        sleep_fn(poll_s)
    raise TimeoutError(f"Instance {machine_id} not paused within {timeout_s}s; last={last}")


def resolve_post_resume(
    *,
    old_id: int,
    before: dict[str, Any],
    resume_payload: dict[str, Any],
    list_fn: Callable[[], list[dict[str, Any]]],
    timeout_s: float = 300.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Determine the live machine after resume (possibly new ID) and wait until ready."""
    claimed = extract_machine_id(resume_payload)
    new_id = int(claimed) if claimed is not None else int(old_id)

    # Prefer claimed ID; if old ID still listed as Running and claimed missing, fall back carefully
    try:
        inst = wait_until_ready(new_id, list_fn=list_fn, timeout_s=timeout_s, sleep_fn=sleep_fn)
    except TimeoutError:
        if new_id != old_id:
            # Try old id in case JSON lacked new id but instance stayed
            inst = wait_until_ready(old_id, list_fn=list_fn, timeout_s=min(60.0, timeout_s), sleep_fn=sleep_fn)
            new_id = old_id
        else:
            raise

    ok, errs = is_legitimate_id_transition(before, inst, old_id=old_id, new_id=int(inst["machine_id"]))
    if not ok:
        raise RuntimeError(
            "Refuse unrelated machine after resume: " + "; ".join(errs)
        )
    return inst
