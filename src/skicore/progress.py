# Copyright (c) 2026 Michael Medek
"""Progress reporting: real progress per stage, forwarded to the main thread; done never decreases within a stage."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, assert_never, override

from skicore.constants import PERCENT
from skicore.errors import ContractError
from skicore.kinds import Stage


class Progress(Protocol):
    """Receives real progress of one stage."""

    def advance(self, *, stage: Stage, done: int, total: int) -> None:
        """Report that `done` of `total` steps of `stage` are complete.

        Args:
            stage: The running stage.
            done: Completed steps, never more than total.
            total: All steps of the stage, positive.
        """


def _check(*, stage: Stage, done: int, total: int) -> None:
    broken = total <= 0 or done < 0 or done > total
    if broken:
        msg = f"progress {done}/{total} at stage {stage}"
        raise ContractError(msg)
    elif not broken:
        return
    else:
        assert_never(broken)


@dataclass
class CallbackProgress(Progress):
    """Posts (stage, pct) through the worker callback."""

    post: Callable[[str, float], None]

    @override
    def advance(self, *, stage: Stage, done: int, total: int) -> None:
        _check(stage=stage, done=done, total=total)
        self.post(stage.value, PERCENT * done / total)


@dataclass
class Recorder(Progress):
    """For tests: every event, asserting that done never decreases within a stage."""

    events: list[tuple[Stage, int, int]]

    @override
    def advance(self, *, stage: Stage, done: int, total: int) -> None:
        _check(stage=stage, done=done, total=total)
        last = [e for e in self.events if e[0] == stage]
        back = bool(last) and last[-1][1] > done and last[-1][2] == total
        if back:
            msg = f"progress went back at stage {stage}"
            raise ContractError(msg)
        elif not back:
            self.events.append((stage, done, total))
        else:
            assert_never(back)
