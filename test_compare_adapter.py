import unittest
from contextlib import contextmanager
from unittest.mock import Mock

from compare_adapter import compare


class PairedTest(unittest.TestCase):
    def test_pair(self):
        model = Mock(enabled=True)

        @contextmanager
        def disabled():
            model.enabled = False
            try:
                yield
            finally:
                model.enabled = True

        model.disable_adapter = disabled
        system = Mock(model=model)
        verses = [{"text": "sample"}]
        system.retrieve.side_effect = [verses, []]
        system.generate_answer.side_effect = lambda q, v, greedy: (model.enabled, v is verses, greedy)
        pair, miss = compare(system, ["a", "b"])
        self.assertEqual(pair["base"], (False, True, True))
        self.assertEqual(pair["adapter"], (True, True, True))
        self.assertTrue(miss["retrieval_miss"])
        self.assertEqual(system.retrieve.call_count, 2)
        self.assertEqual(system.generate_answer.call_count, 2)

    def test_bad_input(self):
        for values in ([], ["a", "a"], [""], "a"):
            with self.assertRaises(ValueError):
                compare(Mock(), values)
