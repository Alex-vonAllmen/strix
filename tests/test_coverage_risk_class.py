"""Which risk classes the coverage report counts as tested (issue #35)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from strix.report.coverage import build_coverage_document, skill_coverage_gaps
from strix.tools.coverage.tools import (
    _list_impl,
    _record_impl,
    get_coverage_entries,
    hydrate_coverage_from_disk,
)


if TYPE_CHECKING:
    from pathlib import Path


_HARD_WORDING = "Treat it as unexamined, not as clean."


def _row(risk_area: str, *, agent_id: str = "agent-1", **extra: Any) -> dict[str, Any]:
    return {"surface": "POST /orders", "risk_area": risk_area, "agent_id": agent_id, **extra}


def _gaps(skill: str, *rows: dict[str, Any]) -> list[str]:
    agents = [{"agent_id": "agent-1", "agent_name": "tester", "skills": [skill]}]
    return [gap["detail"] for gap in skill_coverage_gaps(list(rows), agents)]


def _record(risk_class: str = "", risk_area: str = "approval flow") -> dict[str, Any]:
    return _record_impl(
        surface="POST /orders",
        risk_area=risk_area,
        outcome="no_issue_found",
        evidence="",
        agent_id="agent-1",
        agent_name="tester",
        risk_class=risk_class,
    )


@pytest.mark.parametrize(
    ("skill", "risk_area"),
    [
        ("business_logic", "TOCTOU on approval"),
        ("business_logic", "check-then-act in purge"),
        ("business_logic", "race on balance update"),
        ("business_logic", "concurrent double-approval"),
        ("business_logic", "idempotency-key duplicate creation"),
        ("business_logic", "double-submit"),
        ("business_logic", "double-processing"),
        ("business_logic", "state machine bypass"),
        ("insecure_file_uploads", "attachment validation"),
        ("insecure_file_uploads", "upload validation"),
        ("insecure_file_uploads", "magic byte check"),
        ("weak_password_detection", "weak passwords permitted"),
    ],
)
def test_domain_vocabulary_counts_as_coverage(skill: str, risk_area: str) -> None:
    assert _gaps(skill, _row(risk_area)) == []


@pytest.mark.parametrize("skill", ["mass_assignment", "ssrf"])
def test_untested_class_is_still_called_unexamined(skill: str) -> None:
    [detail] = _gaps(skill, _row("XSS"), _row("TOCTOU on approval"))

    assert _HARD_WORDING in detail


@pytest.mark.parametrize(
    ("skill", "risk_area"),
    [
        ("rce", "login brute force"),
        ("rce", "source map exposure"),
        ("idor", "corridor check"),
        ("sql_injection", "NoSQLi"),
    ],
)
def test_term_inside_another_word_does_not_hide_a_gap(skill: str, risk_area: str) -> None:
    assert len(_gaps(skill, _row(risk_area))) == 1


def test_unclassified_rows_of_the_same_agent_soften_the_claim() -> None:
    [detail] = _gaps("ssrf", _row("webhook target handling"), _row("XSS"))

    assert "no coverage entry names this class; 1 entry may overlap" in detail
    assert _HARD_WORDING not in detail


def test_unclassified_rows_of_another_agent_do_not_soften_the_claim() -> None:
    [detail] = _gaps("ssrf", _row("webhook target handling", agent_id="agent-2"))

    assert _HARD_WORDING in detail


def test_declared_class_decides_over_the_wording() -> None:
    row = _row("SSRF through the import URL", risk_class="xxe")

    assert _gaps("xxe", row) == []
    [detail] = _gaps("ssrf", row)
    assert "1 entry may overlap" in detail


def test_unknown_class_in_a_stored_ledger_falls_back_to_the_wording() -> None:
    assert _gaps("ssrf", _row("SSRF", risk_class="retired_skill")) == []


def test_declared_class_is_stored_listed_and_published(tmp_path: Path) -> None:
    hydrate_coverage_from_disk(tmp_path)
    assert _record("Business-Logic")["success"]

    hydrate_coverage_from_disk(tmp_path)
    entries = get_coverage_entries()
    listing = _list_impl(outcome=None, surface=None, caller_agent_id=None)
    document = build_coverage_document(
        run_record={"status": "completed"},
        entries=entries,
        agent_graph={
            "statuses": {"agent-1": "completed"},
            "metadata": {"agent-1": {"skills": ["business_logic"]}},
        },
        vulnerability_reports=[],
    )

    assert listing["entries"][0]["risk_class"] == "business_logic"
    assert document["entries"][0]["risk_class"] == "business_logic"
    assert document["gaps"] == []


def test_invalid_class_is_rejected_and_nothing_is_stored(tmp_path: Path) -> None:
    hydrate_coverage_from_disk(tmp_path)

    result = _record("not_a_skill")

    assert not result["success"]
    assert "business_logic" in result["errors"][0]
    assert get_coverage_entries() == []


def test_class_is_optional(tmp_path: Path) -> None:
    hydrate_coverage_from_disk(tmp_path)

    assert _record()["success"]
    assert "risk_class" not in get_coverage_entries()[0]
