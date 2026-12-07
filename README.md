# mo-range-query-lib

Offline processor for batched static range queries that reorders them by
block decomposition (Mo's algorithm) to answer the whole batch in
O((N + Q) * sqrt(N)) total time.

## Usage

```python
from mo_range_query_lib import MoQuery, MoRangeQuery


data = [3, 1, 4, 1, 5, 9, 2, 6]


class Sum:
    def __init__(self):
        self.total = 0


state = Sum()
processor = MoRangeQuery(
    size=len(data),
    add_left=lambda s, i: setattr(s, "total", s.total + data[i]),
    remove_left=lambda s, i: setattr(s, "total", s.total - data[i]),
    add_right=lambda s, i: setattr(s, "total", s.total + data[i]),
    remove_right=lambda s, i: setattr(s, "total", s.total - data[i]),
    answer=lambda s, payload: s.total,
)

queries = [
    MoQuery(0, 4, "a"),
    MoQuery(2, 7, "b"),
    MoQuery(5, 5, "c"),
]

for result in processor.process(queries, state):
    print(result.query.payload, result.answer)
```

## Why this exists

Answering Q range queries one at a time costs O(N) per query, so
O(N * Q) overall.  When the queries are known up front and the aggregate
is incrementally maintainable, Mo's algorithm sorts the queries so that
consecutive queries share most of their range, and the two window
pointers move O((N + Q) * sqrt(N)) times in total.

The trade-off is that the library does not know what you are computing.
It only owns the ordering and the pointer movement; the caller owns the
window state and supplies callbacks to add or remove an element on
either side.  That keeps the library dependency-free and usable for
sums, minima, distinct counts, frequency maps, or anything else you can
maintain incrementally.

## The awkward edge

Mo's algorithm requires that removing an element from the window is
possible.  Aggregates that cannot be undone (for example, a plain
maximum without a multiset, or a GCD without per-element counts) cannot
be used with the default add/remove contract.  If you hit that, either
keep per-element counts in your state so removal is exact, or use a
different technique.  The library will happily call your `remove_*`
callbacks; it just cannot make an irreversible aggregate reversible for
you.

Also note that `process` mutates the state you pass in and leaves it
covering the last query in the sorted order, not the last query in the
input order.  Pass a fresh state per batch if you need a clean slate.

## API

- `MoQuery(left, right, payload=None)` — half-open range `[left, right)`.
  Raises `ValueError` if `left < 0` or `right < left`.
- `MoRangeQuery(size, add_left, remove_left, add_right, remove_right, answer)`
  — constructs a processor.  Raises `ValueError` if `size < 0`.
- `MoRangeQuery.process(queries, state) -> list[MoResult]` — answers the
  batch.  Results are returned in the same order as `queries`.
- `MoResult(query, answer)` — a query paired with its answer.

## Design notes

The window stores values eagerly rather than keeping running aggregates. Running
sums drift with floating point over long streams, and recomputing from a small
buffer is cheap enough that the drift is not worth the speed.

