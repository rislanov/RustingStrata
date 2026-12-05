import unittest

from paired_eval import budget_metrics, syntax_valid


def attempt(duration, success, tokens=10, error=None):
    record = {'elapsed_seconds': duration, 'error': error,
              'response': {'usage': {'completion_tokens': tokens}}}
    return (None, {'task': record}, {'task': success})


class PairedEvaluationTests(unittest.TestCase):
    def test_empty_and_failed_responses_are_not_syntax_valid(self):
        self.assertFalse(syntax_valid('', None))
        self.assertFalse(syntax_valid('   \n', None))
        self.assertFalse(syntax_valid('x = 1', 'transport error'))
        self.assertFalse(syntax_valid('def broken(', None))
        self.assertTrue(syntax_valid('x = 1', None))
        self.assertTrue(syntax_valid('return', None))
        self.assertFalse(syntax_valid('return', None, bytecode=True))
        self.assertTrue(syntax_valid('def f(): return 1', None, bytecode=True))

    def test_invalid_timings_cannot_count_as_success(self):
        for value in (float('nan'), float('inf'), 0, -1):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    budget_metrics(['task'], [attempt(value, True)], {'task': 5}, bool)
                with self.assertRaises(ValueError):
                    budget_metrics(['task'], [attempt(1, True)], {'task': value}, bool)

    def test_first_attempt_over_budget_charges_the_full_budget(self):
        result = budget_metrics(['task'], [attempt(8, True)], {'task': 5}, bool)
        self.assertEqual(result['spent_seconds'], 5)
        self.assertEqual(result['attempted'], 1)
        self.assertEqual(result['failed_attempts'], 1)
        self.assertEqual(result['timed_out_attempts'], 1)
        self.assertEqual(result['successful_tasks'], 0)
        self.assertIsNone(result['tokens_per_successful_solution'])

    def test_retry_timeout_and_exhaustion_are_counted(self):
        timed_out = budget_metrics(['task'], [attempt(2, False), attempt(5, True)], {'task': 4}, bool)
        self.assertEqual((timed_out['spent_seconds'], timed_out['attempted'], timed_out['retries_used'], timed_out['failed_attempts']), (4, 2, 1, 2))
        self.assertEqual(timed_out['timed_out_attempts'], 1)
        exhausted = budget_metrics(['task'], [attempt(1, False), attempt(1, False)], {'task': 5}, bool)
        self.assertEqual(exhausted['tasks_exhausted_attempts'], 1)
        self.assertEqual(exhausted['spent_seconds'], 2)

    def test_success_counts_tokens_across_attempts(self):
        result = budget_metrics(['task'], [attempt(1, False, 7), attempt(2, True, 11)], {'task': 5}, bool)
        self.assertEqual(result['successful_tasks'], 1)
        self.assertEqual(result['failed_attempts'], 1)
        self.assertEqual(result['tokens_per_successful_solution'], 18)
        self.assertEqual(result['tasks_exhausted_attempts'], 0)


if __name__ == '__main__':
    unittest.main()
