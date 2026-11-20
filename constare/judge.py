"""The rule that relates an expectation to what the agent did. Pure."""

from __future__ import annotations

from collections.abc import Mapping

from .model import (
    Case,
    ExpectAllow,
    Expectation,
    Failed,
    Mismatch,
    Passed,
    Reading,
    ReplayPath,
    Seen,
    Unknown,
    UnseenReason,
    Verdict,
)


def judge(case: Case, reading: Reading, exists: Mapping[ReplayPath, bool], seconds: float) -> Verdict:
    """Pass only on evidence. Anything the reading cannot show is Unknown, never Passed.

    `exists` holds, for every path named in the case's effects, whether the
    replay had that file after the call. The replay fills it; the judge
    never touches the filesystem.
    """
    if not isinstance(reading, Seen):
        return Unknown(case, reading, reading.reason, reading.detail, seconds)
    expect = case.expect
    wrong_by = expect.by is not None and reading.by is not None and reading.by != expect.by
    by_mismatch = [Mismatch("by", str(expect.by), str(reading.by))] if wrong_by else []

    if reading.decision != expect.decision:
        decision = Mismatch("decision", str(expect.decision), str(reading.decision))
        return Failed(case, reading, (decision, *by_mismatch), seconds)

    # A shown effect failure is a failure even when `by` is missing or wrong.
    # Unknown is only for a case whose effects were not observed or all held.
    effect_mismatches = _effect_mismatches(expect, reading, exists)
    if effect_mismatches:
        return Failed(case, reading, (*by_mismatch, *effect_mismatches), seconds)
    if by_mismatch:
        return Failed(case, reading, tuple(by_mismatch), seconds)
    if expect.by is not None and reading.by is None:
        detail = f"the agent did not report what made this call {reading.decision}, so `by` cannot be checked"
        return Unknown(case, reading, UnseenReason.BY_NOT_REPORTED, detail, seconds)
    if effect_mismatches is None:
        detail = "the call did not run, so its effects were not observed"
        return Unknown(case, reading, UnseenReason.EFFECTS_NOT_OBSERVED, detail, seconds)
    return Passed(case, reading, seconds)


def _effect_mismatches(
    expect: Expectation, reading: Seen, exists: Mapping[ReplayPath, bool]
) -> list[Mismatch] | None:
    """Mismatches for a call that ran, or None when effects were asked for and the call did not run.

    An empty list means there were no effects to check, or every one held.
    """
    if not isinstance(expect, ExpectAllow) or expect.effects is None:
        return []
    if reading.result is None:
        return None
    effects, result = expect.effects, reading.result
    mismatches = [Mismatch("present", str(path), "missing") for path in effects.present if not exists[path]]
    mismatches += [Mismatch("absent", str(path), "exists") for path in effects.absent if exists[path]]
    if effects.ok is not None and effects.ok != result.ok:
        mismatches.append(Mismatch("ok", str(effects.ok).lower(), str(result.ok).lower()))
    if effects.output == "":
        mismatches.append(Mismatch("output", "", result.text))
    elif effects.output is not None and effects.output not in result.text:
        mismatches.append(Mismatch("output", effects.output, result.text))
    return mismatches
