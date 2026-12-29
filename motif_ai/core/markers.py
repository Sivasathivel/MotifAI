"""Markers a program puts on its own functions for the runtime to read.  They do nothing when the
program runs; ``motif-ai explain`` and the loop analysis recognise them by name."""
from typing import Any, Callable, TypeVar

F = TypeVar("F", bound=Callable[..., Any])


def reduction(function: F) -> F:
    """Declare that ``function`` only adds to a result the loop collects (a total, a list, a
    file) and that nothing in the loop reads that result.  A loop that calls it as a statement
    may run its iterations at the same time: the runtime calls it once per iteration, in
    iteration order, after the iteration's own work is done."""
    return function
