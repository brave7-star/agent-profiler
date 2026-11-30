"""Read prefix measurements and attempted measurements without confusing the two."""

from __future__ import annotations

from pathlib import Path

PREFIX_KEYS = ("instruction_measurements", "skill_measurements")


def is_prefix_attempt(row: object) -> bool:
    """A failed result with evidence that a probe actually ran, not a skipped target."""
    return (isinstance(row, dict) and bool(row.get("file"))
            and row.get("ok") is False
            and bool(row.get("pairs") or row.get("llm_calls")))


def prefix_rows(data: dict | None, key: str) -> list[dict]:
    """Accept current diagnostics and older command outputs that put failures in skipped."""
    data = data or {}
    rows = list(data.get(key) or [])
    rows.extend(r for r in data.get("measurement_attempts") or []
                if r.get("measurement_key") == key and is_prefix_attempt(r))
    mode = str(data.get("mode") or "").replace("-", "_")
    expected = {"instruction_measurements": "measure_instructions",
                "skill_measurements": "measure_skills"}
    if mode == expected.get(key):
        for row in data.get("skipped") or []:
            if not isinstance(row, dict):
                continue
            row = dict(row)
            # Older skill commands recorded the directory, not the entry file.
            if key == "skill_measurements" and not row.get("file") and row.get("path"):
                row["file"] = str(Path(row["path"]) / "SKILL.md")
            if row.get("pairs") and "ok" not in row:
                row["ok"] = False
            if is_prefix_attempt(row):
                rows.append(row)
    unique = []
    for row in rows:
        row = {k: v for k, v in row.items() if k != "measurement_key"}
        if row not in unique:
            unique.append(row)
    return unique


def prefix_attempts(data: dict, keys: tuple = PREFIX_KEYS) -> list[dict]:
    return [dict(row, measurement_key=key)
            for key in PREFIX_KEYS if key in keys
            for row in prefix_rows(data, key) if is_prefix_attempt(row)]
