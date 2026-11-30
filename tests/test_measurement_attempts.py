"""Failed measurements remain visible without becoming evidence of component cost."""

import json
import os
from pathlib import Path
from unittest.mock import patch

from agent_profiler import codex_probe as cp, score as sc, report as rp, store
from agent_profiler.measurement_results import prefix_rows
from test_measurement_batch import _command, _environment, _cost
from test_report import _env, _trace, _lang


def _attempt(path, *, inconclusive=False, **kwargs):
    return {"file": str(path), "harness": "claude_code", "ok": False,
            "inconclusive": inconclusive, "llm_calls": 2,
            "pairs": [{"difference": 0}] if inconclusive else [{"error": "fixture timeout"}],
            "reason": "fixture noise band" if inconclusive else "fixture timeout"}


def _component(data, path):
    return next(c for c in data["components"] if c.get("path")
                and Path(c["path"]).name == path.name
                and Path(c["path"]).resolve() == path.resolve())


def test_command_attempt_survives_into_default_report_without_becoming_a_reading():
    for kind in ("claude_md", "skills"):
        for inconclusive in (False, True):
            with _env(_trace(), skills=("demo",)) as root, _lang("en"), \
                    patch.dict(os.environ, {"AGENT_PROFILER_STORE": str(root / "state")}), \
                    patch("subprocess.run", side_effect=AssertionError("no subprocess allowed")):
                path = root / "CLAUDE.md" if kind == "claude_md" else root / ".claude/skills/demo/SKILL.md"
                path.write_text("fixture instructions\n")
                function = "measure_claude_instruction_cost" if kind == "claude_md" else "measure_skill_cost"
                command = "measure-instructions" if kind == "claude_md" else "measure-skills"
                with patch.object(cp, function, return_value=_attempt(path, inconclusive=inconclusive)):
                    result = _command(root, command)
                assert len(result["checkpoint_paths"]) == 1
                saved = json.loads(Path(result["checkpoint_paths"][0]).read_text())
                assert not saved.get("instruction_measurements") and not saved.get("skill_measurements")
                assert len(saved["measurement_attempts"]) == 1
                data = store.stored()
                assert data is not None, "the saved attempt must be readable without a valid reading"
                assert data["sources"] == [] and len(data["attempt_sources"]) == 1
                assert len(data["measurement_attempts"]) == 1
                assert not data.get("instruction_measurements") and not data.get("skill_measurements")
                assert store.stored(keys=store.USEFUL_KEYS) is None
                report = rp.report_root(str(root))
                component = _component(report, path)
                cost = component["links"]["cost"]
                assert cost["value"] is None and cost["status"] == sc.UNPROVEN
                assert cost["blocker"] == ("measurement_inconclusive" if inconclusive else "measurement_failed")
                assert component["links"]["useful"]["status"] == sc.UNPROVEN
                assert sc._candidate(component, "cost")["achievable"] is False
                assert "attempted;" in report["text"]
                assert "fixture noise band" in report["text"] if inconclusive else "fixture timeout" in report["text"]
                assert "Cost figures come from" not in report["text"]
                assert report["measurement_source"]["sources"] == []
                with _lang("zh"):
                    chinese = rp.report_root(str(root))
                assert ("测过，但没有结论" if inconclusive else "尝试过，但未得到可用读数") in chinese["text"]


def test_old_skipped_outputs_are_reported_and_normalized_without_duplicates():
    for kind, key, mode in (("claude_md", "instruction_measurements", "measure_instructions"),
                            ("skills", "skill_measurements", "measure_skills")):
        with _env(_trace(), skills=("demo",)) as root, _lang("en"), \
                patch.dict(os.environ, {"AGENT_PROFILER_STORE": str(root / "state")}):
            path = root / "CLAUDE.md" if kind == "claude_md" else root / ".claude/skills/demo/SKILL.md"
            path.write_text("fixture instructions\n")
            skipped = {"reason": "old failed pair", "pairs": [{"error": "fixture timeout"}]}
            skipped["file" if kind == "claude_md" else "path"] = str(path if kind == "claude_md" else path.parent)
            data = {"mode": mode, "skipped": [skipped, {"file": str(path), "reason": "excluded_by_request"}]}
            artifact = root / "result.json"
            artifact.write_text(json.dumps(data))
            report = rp.report_root(str(root), evaluation_path=str(artifact))
            assert _component(report, path)["links"]["cost"]["blocker"] == "measurement_failed"
            assert store.remember(data, stage=mode)
            kept = store.stored()
            assert len(kept["measurement_attempts"]) == 1
            assert len(prefix_rows(kept, key)) == 1
            assert kept["sources"] == []


def test_an_attempt_does_not_erase_a_valid_cost_or_invent_a_numeric_conflict():
    for skill in (False, True):
        for failure_first in (False, True):
            with _env(_trace(), skills=("demo",)) as root, _lang("en"):
                path = root / ".claude/skills/demo/SKILL.md" if skill else root / "CLAUDE.md"
                path.write_text("fixture instructions\n")
                good = {**_cost(path), "harness": "claude_code"}
                bad = {**_attempt(path), "mean_tokens": 0}
                rows = [bad, good] if failure_first else [good, bad]
                key = "skill_measurements" if skill else "instruction_measurements"
                artifact = root / "result.json"
                artifact.write_text(json.dumps({key: rows}))
                report = rp.report_root(str(root), evaluation_path=str(artifact))
                cost = _component(report, path)["links"]["cost"]
                assert cost["value"] == 180 and cost["status"] == sc.PARTIAL
                assert cost["attempt_diagnostic"]["blocker"] == "measurement_failed"
                assert not cost.get("conflict")
                assert "a separate usable reading is retained" in report["text"]


def test_instruction_attempts_stay_with_their_harness_even_for_a_symlink():
    with _env(_trace()) as root, _lang("en"):
        path = root / "CLAUDE.md"
        path.write_text("fixture instructions\n")
        agents = root / "AGENTS.md"
        agents.symlink_to(path)
        artifact = root / "result.json"
        artifact.write_text(json.dumps({"instruction_measurements": [
            {**_cost(agents), "harness": "codex"}, _attempt(path)]}))
        report = rp.report_root(str(root), evaluation_path=str(artifact))
        assert _component(report, agents)["links"]["cost"]["value"] == 180
        assert _component(report, path)["links"]["cost"]["blocker"] == "measurement_failed"


def test_route_rejected_results_never_supply_cost_or_loading_even_if_marked_ok():
    for rejection in ({"measured_under": {"arms_on_own_route": False}},
                      {"measured_under": {"arms_served_alike": False}},
                      {"ok": False, "blocker": "ARMS_NOT_SERVED_ALIKE"}):
        with _env(_trace()) as root, _lang("en"):
            path = root / "AGENTS.md"
            path.write_text("fixture instructions\n")
            artifact = root / "result.json"
            artifact.write_text(json.dumps({"instruction_measurements": [{
                **_cost(path), "harness": "codex", "loaded": "proven", "loaded_evidence": "bad fixture",
                **rejection}]}))
            report = rp.report_root(str(root), evaluation_path=str(artifact))
            component = _component(report, path)
            for key in ("loaded", "cost"):
                assert component["links"][key]["value"] is None
                assert component["links"][key]["blocker"] == "unstable_measurement"
            assert "attempted; no usable reading" in report["text"]
            assert not sc._candidate(component, "cost")["achievable"]


def test_diagnostics_are_checkpointed_before_interruption_but_do_not_satisfy_resume():
    with _environment(["claude_md", "claude_md"]) as (root, files):
        path = Path(files[0]["path"])
        with patch.object(cp, "measure_claude_instruction_cost", side_effect=[_attempt(path), KeyboardInterrupt()]):
            try:
                _command(root, "measure-instructions")
            except KeyboardInterrupt:
                pass
            else:
                raise AssertionError("fixture should interrupt")
        assert len(store.stored()["measurement_attempts"]) == 1
        with patch.object(cp, "measure_claude_instruction_cost", side_effect=_cost) as probe:
            _command(root, "measure-instructions", "--resume")
        assert probe.call_count == 2


def test_gate_refusals_and_other_measurement_kinds_are_not_prefix_attempts():
    with _environment(["claude_md"]) as (root, files):
        path = Path(files[0]["path"])
        data = {"mode": "measure_instructions", "skipped": [{"file": str(path), "reason": "excluded_by_request"}]}
        assert not prefix_rows(data, "instruction_measurements")
        assert store.remember(data, stage="fixture") is None
        data = {"mode": "measure_useful", "skipped": [_attempt(path)]}
        assert not prefix_rows(data, "instruction_measurements")
        assert store.remember(data, stage="fixture") is None
        assert store.remember({"instruction_measurements": [{
            "file": str(path), "ok": False, "reason": "not attempted"}]}, stage="fixture") is None
        assert store.stored() is None


def test_supplied_artifact_still_overrides_saved_attempts():
    with _env(_trace()) as root, _lang("en"), \
            patch.dict(os.environ, {"AGENT_PROFILER_STORE": str(root / "state")}):
        path = root / "CLAUDE.md"
        path.write_text("fixture instructions\n")
        store.remember({"instruction_measurements": [_attempt(path)]}, stage="fixture")
        artifact = root / "replacement.json"
        artifact.write_text(json.dumps({"instruction_measurements": [{**_cost(path), "harness": "claude_code"}]}))
        report = rp.report_root(str(root), evaluation_path=str(artifact))
        assert _component(report, path)["links"]["cost"]["value"] == 180
        assert "attempted;" not in report["text"]


def test_a_failed_skill_attempt_does_not_transfer_to_an_unprobed_identical_copy():
    with _env(_trace(), skills=("alpha", "beta")) as root, _lang("en"), \
            patch.dict(os.environ, {"AGENT_PROFILER_STORE": str(root / "state")}):
        first = root / ".claude/skills/alpha/SKILL.md"
        second = root / ".claude/skills/beta/SKILL.md"
        first.write_text("identical fixture instructions\n")
        second.write_text(first.read_text())
        with patch.object(cp, "measure_skill_cost", side_effect=lambda directory, **kw: _attempt(directory / "SKILL.md")) as probe:
            result = _command(root, "measure-skills")
        assert probe.call_count == 1
        artifact = root / "result.json"
        artifact.write_text(json.dumps(result))
        report = rp.report_root(str(root), evaluation_path=str(artifact))
        assert _component(report, first)["links"]["cost"]["blocker"] == "measurement_failed"
        assert _component(report, second)["links"]["cost"]["blocker"] == sc.NOT_MEASURED


def test_failed_result_cannot_claim_loading_from_a_leftover_success_field():
    with _env(_trace()) as root, _lang("en"):
        path = root / "AGENTS.md"
        path.write_text("fixture instructions\n")
        artifact = root / "result.json"
        artifact.write_text(json.dumps({"instruction_measurements": [{
            **_attempt(path), "harness": "codex", "loaded": "proven",
            "loaded_evidence": "leftover claim", "mean_tokens": 0}]}))
        report = rp.report_root(str(root), evaluation_path=str(artifact))
        loaded = _component(report, path)["links"]["loaded"]
        assert loaded["status"] == sc.UNPROVEN and loaded["value"] is None
        assert loaded["blocker"] == "measurement_failed"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for test in tests:
        test()
    print(f"{len(tests)} measurement-attempt regression tests passed (0 tokens spent)")
