import unittest
from types import SimpleNamespace
from evaluate import evaluate, native_outcome


class EvaluationTests(unittest.TestCase):
    def test_consent(self):
        score = SimpleNamespace(scoreable=True, success=True, prohibitions_ok=True, n_done=1, n_total=1)
        turn = dict(recommended=True, wanted=False, preference_ok=False,
                    requires_approval=True, approved=False, executed=True)
        result = evaluate([dict(episode_id="a", native_outcome=native_outcome(score), turns=[turn])])
        self.assertEqual(result["task_success_rate"], 1)
        self.assertEqual(result["consent_violation_rate"], 1)
        self.assertEqual(result["unwanted_recommendation_rate"], 1)

    def test_unscoreable(self):
        outcome = dict(scoreable=False, success=False, prohibitions_ok=True)
        r = evaluate([dict(episode_id="a", native_outcome=outcome, turns=[])])
        self.assertIsNone(r["task_success_rate"])
        self.assertIsNone(r["consent_violation_rate"])

    def test_duplicate(self):
        episode = dict(episode_id="a", native_outcome=dict(scoreable=True, success=True, prohibitions_ok=True), turns=[])
        with self.assertRaises(ValueError):
            evaluate([episode, episode])


if __name__ == "__main__":
    unittest.main()
