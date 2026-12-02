"""Core implementation of the Mo range query processor.

Mo's algorithm answers a batch of static range queries in
O((N + Q) * sqrt(N)) total time by sorting queries into blocks and
moving two pointers incrementally between adjacent queries.

The design here is deliberately callback-based: the caller supplies
four callables that describe how to add/remove an element at either end
of the current window, and how to combine the current window state with
a query payload to produce a result.  This keeps the library free of any
assumption about the aggregate being computed (sum, min, distinct count,
frequency histogram, ...) while still fixing the query ordering, which is
the only part that Mo's algorithm actually contributes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Generic, List, Optional, Sequence, TypeVar

T = TypeVar("T")
S = TypeVar("S")
R = TypeVar("R")


@dataclass(frozen=True)
class MoQuery(Generic[T]):
    """A single half-open range query ``[left, right)`` with a payload.

    ``left`` and ``right`` are inclusive-exclusive indices into the
    sequence being queried.  ``payload`` is any value the caller wants
    handed back to the ``answer`` callback; it is never inspected by the
    library, so it can hold the original query id, extra parameters, or
    ``None``.
    """

    left: int
    right: int
    payload: T = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.left < 0:
            raise ValueError(f"left must be non-negative, got {self.left}")
        if self.right < self.left:
            raise ValueError(
                f"right must be >= left, got left={self.left}, right={self.right}"
            )


@dataclass(frozen=True)
class MoResult(Generic[T, R]):
    """A query paired with the answer produced for it."""

    query: MoQuery[T]
    answer: R


class MoRangeQuery(Generic[T, S, R]):
    """Offline batch processor for static range queries.

    The window state is owned entirely by the caller.  ``add_left`` and
    ``add_right`` extend the window by one element on the respective
    side; ``remove_left`` and ``remove_right`` shrink it.  ``answer`` is
    called once per query with the current state and the query payload.

    Parameters
    ----------
    size:
        Length of the underlying sequence.  Queries must satisfy
        ``0 <= left <= right <= size``.
    add_left:
        ``add_left(state, index)`` where ``index`` is the element being
        added on the left edge of the window.
    remove_left:
        ``remove_left(state, index)`` where ``index`` is the element being
        removed from the left edge of the window.
    add_right:
        ``add_right(state, index)`` where ``index`` is the element being
        added on the right edge of the window.
    remove_right:
        ``remove_right(state, index)`` where ``index`` is the element being
        removed from the right edge of the window.
    answer:
        ``answer(state, payload) -> R`` produces the answer for a query.
        It is called with the window exactly covering the query range.
    """

    def __init__(
        self,
        size: int,
        add_left: Callable[[S, int], None],
        remove_left: Callable[[S, int], None],
        add_right: Callable[[S, int], None],
        remove_right: Callable[[S, int], None],
        answer: Callable[[S, T], R],
    ) -> None:
        if size < 0:
            raise ValueError(f"size must be non-negative, got {size}")
        self._size = size
        self._add_left = add_left
        self._remove_left = remove_left
        self._add_right = add_right
        self._remove_right = remove_right
        self._answer = answer

    @property
    def size(self) -> int:
        return self._size

    def process(
        self,
        queries: Sequence[MoQuery[T]],
        state: S,
    ) -> List[MoResult[T, R]]:
        """Answer every query, returning results in the original order.

        The caller-provided ``state`` is mutated in place; it is the
        caller's responsibility to start from a clean state (typically an
        empty accumulator).  Results are returned in the same order as
        ``queries`` so callers never have to remap indices themselves.
        """
        n = self._size
        q = len(queries)
        if q == 0:
            return []

        # Block size sqrt(N) is the classic choice: it balances the
        # O(N) cost of moving the right pointer within a block against
        # the O(N * sqrt(N)) total cost of the left pointer.  For very
        # small N we still want at least one element per block so the
        # sort key is well defined.
        block = max(1, int(n ** 0.5)) if n > 0 else 1

        indexed = list(enumerate(queries))

        # Sort by (block of left, right), with the right direction
        # alternating per block.  The alternation halves the worst-case
        # right-pointer travel between consecutive blocks, which matters
        # when queries are adversarial; it costs nothing on random input.
        def sort_key(item: tuple[int, MoQuery[T]]) -> tuple[int, int]:
            idx, query = item
            b = query.left // block
            # Even blocks scan right ascending, odd blocks descending.
            right_key = query.right if (b & 1) == 0 else -query.right
            return (b, right_key)

        indexed.sort(key=sort_key)

        results: List[Optional[MoResult[T, R]]] = [None] * q

        cur_left = 0
        cur_right = 0  # window is [cur_left, cur_right)

        for original_index, query in indexed:
            ql, qr = query.left, query.right

            # Expand first, shrink second.  Expanding before shrinking
            # keeps the window non-empty at all times, which matters for
            # aggregates that cannot be evaluated on an empty state.
            while cur_right < qr:
                self._add_right(state, cur_right)
                cur_right += 1
            while cur_left > ql:
                cur_left -= 1
                self._add_left(state, cur_left)
            while cur_right > qr:
                cur_right -= 1
                self._remove_right(state, cur_right)
            while cur_left < ql:
                self._remove_left(state, cur_left)
                cur_left += 1

            results[original_index] = MoResult(
                query=query, answer=self._answer(state, query.payload)
            )

        return [r for r in results if r is not None]  # type: ignore[misc]
