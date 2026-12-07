"""Verify the logical clock, prompt parity, reset behavior, and resume offline.

Run python -m unittest -v anticipate.tests.test_experiment from the repo root.
"""

import json
import tempfile
import unittest
from itertools import islice
from pathlib import Path
from unittest.mock import Mock, patch

from anticipate.check_forecast import load_snapshots
from anticipate.conditions import Condition, FakeModel, ModelReply, VLLMModel
from anticipate.planner import warning_text
from anticipate.play import play
from anticipate.reflex import reflex_path
from anticipate.run_experiment import cases, run


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.trap = next(row for row in load_snapshots() if row["id"] == "E-s1-t17-31")
        cls.start = {"difficulty": "E", "seed": 0}

    def test_delayed_action_lands_exactly_and_reflex_plays_while_waiting(self):
        model = Mock(return_value=ModelReply("S", 2900))
        rows = play(Condition("full_thinking"), self.start, "live", 1000, 4, 0, model=model)
        self.assertEqual([row["source"] for row in rows], ["reflex", "reflex", "llm", "reflex"])
        self.assertEqual([row["turn"] for row in rows], [0, 1, 2, 3])
        self.assertEqual(rows[0]["job"]["landing_turn"], 2)
        self.assertTrue(rows[0]["job_pending"])
        self.assertTrue(rows[1]["job_pending"])
        self.assertEqual(rows[2]["job"]["call_turn"], 2)
        self.assertEqual(rows[2]["action"], "S")
        self.assertEqual(model.call_count, 2)

    def test_delayed_action_keeps_priority_over_same_turn_new_reply(self):
        model = Mock(side_effect=[ModelReply("S", 1000), ModelReply("D", 2)])
        rows = play(Condition("full_thinking"), self.start, "live", 1000, 2, 0, model=model)
        self.assertEqual(rows[1]["job"]["landing_turn"], 1)
        self.assertEqual(rows[1]["action"], "S")
        self.assertIn("same_turn_action_dropped", rows[1]["events"])

    def test_parity_warning_is_present_only_for_a_predicted_hazard(self):
        observations = (self.trap["observation"],
                        {"state": {"player_states": 8, "car_states": [], "game_turn": 0}})
        for name, budget in (("instant", None), ("full_thinking", None),
                             ("fixed_budget", 1000), ("time_window", None)):
            for variant in "ABC":
                with self.subTest(name=name, variant=variant):
                    condition = Condition(name, budget, variant)
                    hazardous, clear = (
                        condition.request(obs, reflex_path(obs), 1000, 0).prompt
                        for obs in observations
                    )
                    self.assertTrue(hazardous.endswith(warning_text(observations[0], variant)))
                    self.assertIn("\n\nWARNING\n", hazardous)
                    self.assertNotIn("\n\nWARNING\n", clear)

    def test_plan_overrides_reflex_then_hands_back(self):
        rows = play(Condition("anticipatory", 1000), self.trap, "frozen", 1000, 8, 1)
        self.assertEqual([row["source"] for row in rows], ["reflex"] + ["plan"] * 5 + ["reflex"] * 2)
        self.assertTrue(rows[1]["plan_ready"])
        self.assertEqual([row["action"] for row in rows[1:6]], ["D"] * 5)

    def test_late_plan_drops_elapsed_slots(self):
        def model(request):
            return ModelReply("Plan: " + " ".join("D" * request.n_moves), 2500)

        rows = play(Condition("anticipatory", 1000), self.trap, "frozen", 1000, 7, 1, model=model)
        self.assertEqual([row["source"] for row in rows[:3]], ["reflex", "reflex", "plan"])
        self.assertEqual(rows[2]["plan_dropped"], 1)
        self.assertIn("late_plan_moves_dropped", rows[2]["events"])

    def test_crash_clears_cached_moves(self):
        model = Mock(return_value=ModelReply("Plan: U U S U U", 1000))
        rows = play(Condition("anticipatory", 1000), self.trap, "frozen", 1000, 7, 1, model=model)
        self.assertTrue(rows[4]["crash"])
        self.assertEqual(rows[4]["source"], "plan")
        self.assertEqual(rows[4]["plan_dropped"], 1)
        self.assertFalse(rows[4]["job_pending"])
        self.assertNotEqual(rows[5]["source"], "plan")

    def test_crash_cancels_pending_job(self):
        model = Mock(return_value=ModelReply("S", 20_000))
        rows = play(Condition("full_thinking"), self.trap, "frozen", 1000, 7, 1, model=model)
        self.assertTrue(rows[4]["crash"])
        self.assertIn("pending_job_cancelled", rows[4]["events"])
        self.assertFalse(rows[4]["job_pending"])
        self.assertEqual(rows[5]["job"]["call_turn"], rows[5]["turn"])

    def test_time_window_always_lands_same_turn_with_fake(self):
        for speed in (4000, 1000, 250):
            with self.subTest(speed=speed):
                rows = play(Condition("time_window"), self.start, "live", speed, 4, 0)
                self.assertTrue(all(row["job"]["landing_turn"] == row["turn"] for row in rows))
                self.assertTrue(all(row["B"] == speed - 1 for row in rows))
                self.assertTrue(all(row["source"] == "llm" for row in rows))

    def test_force_close_fits_real_adapter_time_window_envelope(self):
        requests = []

        def send(url, route, payload):
            cap = payload["max_tokens"]
            requests.append((route, cap))
            if route == "/chat/completions":
                choice = dict(message=dict(reasoning_content="trace"), finish_reason="length")
            else:
                choice = dict(text="U", finish_reason="stop")
            return dict(choices=[choice], usage=dict(completion_tokens=cap)), None, 0

        tok = Mock()
        tok.apply_chat_template.return_value = "board\n<think>"
        with patch("anticipate.conditions.tokenizer", return_value=tok), patch("anticipate.conditions.post", side_effect=send):
            model = VLLMModel("http://fake.invalid/v1")
            rows = play(Condition("time_window"), self.start, "live", 250, 1, 0, model=model)
        self.assertEqual(requests, [("/chat/completions", 233), ("/completions", 16)])
        self.assertEqual(rows[0]["tokens"], 249)
        self.assertEqual(rows[0]["job"]["delay"], 0)
        self.assertEqual(rows[0]["action"], "U")

    def test_reruns_produce_identical_logs(self):
        condition = Condition("anticipatory", 1000)
        first = play(condition, self.trap, "frozen", 1000, 10, 1)
        self.assertEqual(first, play(condition, self.trap, "frozen", 1000, 10, 1))

    def test_resume_skips_finished_cases(self):
        case = next(case for case in cases(final=False, backend="fake", variants=["A"])
                    if case[1].name == "instant")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            first = run([case], path, workers=2, model=FakeModel())
            saved = path.read_bytes()
            model = Mock(side_effect=AssertionError)
            second = run([case], path, workers=2, model=model)
            model.assert_not_called()
            self.assertEqual(second, (first[0], 1, 0))
            self.assertEqual(path.read_bytes(), saved)

    def test_parallel_and_serial_runs_have_identical_jsonl(self):
        sample = list(islice(cases(final=False, backend="fake", variants=["A"]), 5))
        with tempfile.TemporaryDirectory() as directory:
            serial = Path(directory) / "serial.jsonl"
            parallel = Path(directory) / "parallel.jsonl"
            run(sample, serial, workers=1, model=FakeModel())
            run(sample, parallel, workers=3, model=FakeModel())
            self.assertEqual(sorted(serial.read_text().splitlines()), sorted(parallel.read_text().splitlines()))

    def test_resume_retries_failed_attempts(self):
        config, _, start = next(cases(final=False, backend="fake", variants=["A"]))
        case = ({**config, "condition": "instant"}, Condition("instant"), start)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            failure = Mock(return_value=ModelReply("", 0, error="temporary failure"))
            self.assertEqual(run([case], path, workers=1, model=failure), ([], 0, 1))
            rows, skipped, failed = run([case], path, workers=1, model=FakeModel())
            self.assertEqual((len(rows), skipped, failed), (1, 0, 0))
            self.assertEqual([json.loads(line)["status"] for line in path.read_text().splitlines()],
                             ["failed", "finished"])

    def test_final_grid_uses_test_seeds_and_hazard_states_only(self):
        grid = [config for config, _, _ in cases(final=True, backend="fake", variants=["A"])]
        self.assertEqual({case["seed"] for case in grid}, set(range(2, 8)))
        self.assertEqual({case["speed"] for case in grid}, {250, 1000})
        self.assertEqual({case["B"] for case in grid if case["condition"] == "anticipatory"}, {1000, 2000})
        frozen = {case["snapshot"] for case in grid if case["mode"] == "frozen"}
        self.assertEqual(len(frozen), 100)
        self.assertEqual(len(grid), 9 * 2 * (100 + 12))

    def test_pilot_uses_dev_seeds_only(self):
        self.assertEqual({c["seed"] for c, _, _ in cases(final=False, backend="fake", variants=["A"])}, {0, 1})


if __name__ == "__main__":
    unittest.main()
