import unittest

from mo_range_query_lib import MoQuery, MoRangeQuery, MoResult


class SumAccumulator:
    """Mutable window state used by the sum tests."""

    __slots__ = ("total",)

    def __init__(self) -> None:
        self.total = 0


class SumHandlers:
    """Bundle of callbacks for the classic range-sum problem."""

    def __init__(self, data):
        self.data = data

    def add_left(self, state: SumAccumulator, index: int) -> None:
        state.total += self.data[index]

    def remove_left(self, state: SumAccumulator, index: int) -> None:
        state.total -= self.data[index]

    def add_right(self, state: SumAccumulator, index: int) -> None:
        state.total += self.data[index]

    def remove_right(self, state: SumAccumulator, index: int) -> None:
        state.total -= self.data[index]

    def answer(self, state: SumAccumulator, payload):
        return state.total


def make_sum_processor(data):
    handlers = SumHandlers(data)
    return MoRangeQuery(
        size=len(data),
        add_left=handlers.add_left,
        remove_left=handlers.remove_left,
        add_right=handlers.add_right,
        remove_right=handlers.remove_right,
        answer=handlers.answer,
    )


class MoQueryValidationTests(unittest.TestCase):
    def test_negative_left_rejected(self):
        with self.assertRaises(ValueError):
            MoQuery(left=-1, right=0)

    def test_right_before_left_rejected(self):
        with self.assertRaises(ValueError):
            MoQuery(left=3, right=2)

    def test_empty_range_allowed(self):
        q = MoQuery(left=2, right=2)
        self.assertEqual(q.left, 2)
        self.assertEqual(q.right, 2)

    def test_payload_defaults_to_none(self):
        q = MoQuery(left=0, right=1)
        self.assertIsNone(q.payload)


class MoRangeQueryTests(unittest.TestCase):
    def test_empty_query_list(self):
        proc = make_sum_processor([1, 2, 3])
        state = SumAccumulator()
        self.assertEqual(proc.process([], state), [])

    def test_single_query_full_range(self):
        data = [1, 2, 3, 4, 5]
        proc = make_sum_processor(data)
        state = SumAccumulator()
        results = proc.process([MoQuery(0, 5, "full")], state)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].answer, 15)
        self.assertEqual(results[0].query.payload, "full")

    def test_single_element_and_empty_ranges(self):
        data = [10, 20, 30]
        proc = make_sum_processor(data)
        state = SumAccumulator()
        queries = [
            MoQuery(1, 2, "one"),
            MoQuery(1, 1, "empty"),
            MoQuery(0, 0, "empty-start"),
            MoQuery(3, 3, "empty-end"),
        ]
        results = proc.process(queries, state)
        self.assertEqual([r.answer for r in results], [20, 0, 0, 0])

    def test_results_preserve_input_order(self):
        data = [1, 1, 1, 1, 1, 1]
        proc = make_sum_processor(data)
        state = SumAccumulator()
        # Deliberately unsorted: process must still return in this order.
        queries = [
            MoQuery(4, 6, "d"),
            MoQuery(0, 2, "a"),
            MoQuery(3, 5, "c"),
            MoQuery(1, 3, "b"),
        ]
        results = proc.process(queries, state)
        self.assertEqual([r.query.payload for r in results], ["d", "a", "c", "b"])
        self.assertEqual([r.answer for r in results], [2, 2, 2, 2])

    def test_answers_match_brute_force(self):
        # A pseudo-random but deterministic data set and query list.
        data = [(i * 37 + 11) % 101 for i in range(64)]
        proc = make_sum_processor(data)
        state = SumAccumulator()
        queries = []
        for i in range(50):
            left = (i * 13) % 64
            right = left + ((i * 7) % (65 - left))
            queries.append(MoQuery(left, right, i))
        results = proc.process(queries, state)

        expected = [sum(data[q.left:q.right]) for q in queries]
        self.assertEqual([r.answer for r in results], expected)

    def test_window_state_is_clean_between_queries(self):
        # After processing, the state should reflect the final window,
        # not an accumulation of every intermediate window.  We verify by
        # running a second batch on the same processor with a fresh state
        # and comparing to brute force again.
        data = [2, 4, 6, 8, 10, 12]
        proc = make_sum_processor(data)
        first_state = SumAccumulator()
        first = proc.process([MoQuery(0, 6)], first_state)
        self.assertEqual(first[0].answer, 42)

        second_state = SumAccumulator()
        second = proc.process([MoQuery(1, 4)], second_state)
        self.assertEqual(second[0].answer, 18)

    def test_adjacent_queries_do_not_leak(self):
        data = [5, 5, 5, 5, 5]
        proc = make_sum_processor(data)
        state = SumAccumulator()
        queries = [MoQuery(0, 1), MoQuery(1, 2), MoQuery(2, 3), MoQuery(3, 4)]
        results = proc.process(queries, state)
        self.assertEqual([r.answer for r in results], [5, 5, 5, 5])

    def test_size_zero_with_empty_queries(self):
        proc = make_sum_processor([])
        state = SumAccumulator()
        self.assertEqual(proc.process([], state), [])

    def test_size_zero_with_empty_range_query(self):
        proc = make_sum_processor([])
        state = SumAccumulator()
        results = proc.process([MoQuery(0, 0, "z")], state)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].answer, 0)
        self.assertEqual(results[0].query.payload, "z")

    def test_negative_size_rejected(self):
        with self.assertRaises(ValueError):
            MoRangeQuery(
                size=-1,
                add_left=lambda s, i: None,
                remove_left=lambda s, i: None,
                add_right=lambda s, i: None,
                remove_right=lambda s, i: None,
                answer=lambda s, p: None,
            )

    def test_size_property(self):
        proc = make_sum_processor([1, 2, 3])
        self.assertEqual(proc.size, 3)

    def test_result_is_mo_result_instance(self):
        proc = make_sum_processor([1])
        state = SumAccumulator()
        results = proc.process([MoQuery(0, 1)], state)
        self.assertIsInstance(results[0], MoResult)
        self.assertIsInstance(results[0].query, MoQuery)

    def test_payload_is_passed_through_untouched(self):
        proc = make_sum_processor([1, 2, 3])
        state = SumAccumulator()
        payload = {"id": 7, "tag": "x"}
        results = proc.process([MoQuery(0, 3, payload)], state)
        self.assertIs(results[0].query.payload, payload)

    def test_answer_callback_receives_state_and_payload(self):
        seen = []

        def answer(state, payload):
            seen.append((state.total, payload))
            return state.total

        data = [1, 2, 3]
        handlers = SumHandlers(data)
        proc = MoRangeQuery(
            size=len(data),
            add_left=handlers.add_left,
            remove_left=handlers.remove_left,
            add_right=handlers.add_right,
            remove_right=handlers.remove_right,
            answer=answer,
        )
        state = SumAccumulator()
        proc.process([MoQuery(0, 2, "a"), MoQuery(1, 3, "b")], state)
        self.assertEqual([p for _, p in seen], ["a", "b"])
        self.assertEqual([t for t, _ in seen], [3, 5])

    def test_duplicate_queries(self):
        data = [1, 2, 3, 4]
        proc = make_sum_processor(data)
        state = SumAccumulator()
        queries = [MoQuery(1, 3, "x"), MoQuery(1, 3, "y"), MoQuery(1, 3, "z")]
        results = proc.process(queries, state)
        self.assertEqual([r.answer for r in results], [5, 5, 5])
        self.assertEqual([r.query.payload for r in results], ["x", "y", "z"])

    def test_single_pass_over_all_prefixes(self):
        # Every prefix query in order exercises the right-pointer path.
        data = [1, 2, 3, 4, 5, 6, 7, 8]
        proc = make_sum_processor(data)
        state = SumAccumulator()
        queries = [MoQuery(0, i, i) for i in range(len(data) + 1)]
        results = proc.process(queries, state)
        expected = [sum(data[:i]) for i in range(len(data) + 1)]
        self.assertEqual([r.answer for r in results], expected)

    def test_single_pass_over_all_suffixes(self):
        data = [1, 2, 3, 4, 5]
        proc = make_sum_processor(data)
        state = SumAccumulator()
        queries = [MoQuery(i, len(data), i) for i in range(len(data) + 1)]
        results = proc.process(queries, state)
        expected = [sum(data[i:]) for i in range(len(data) + 1)]
        self.assertEqual([r.answer for r in results], expected)


if __name__ == "__main__":
    unittest.main()
