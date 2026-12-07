"""Evaluate budget-capped plans on the first eligible Freeway dev snapshots.

Run python -m anticipate.check_planner --fake for the CPU pipeline, or pass
--model-url to use the existing vLLM service. Results append as JSONL under
anticipate/results. See anticipate/tests/test_planner.py for planner tests.
"""

import argparse
import json
from pathlib import Path
from statistics import mean, median
from uuid import uuid4

from age_study.collect_calls import MODEL, TEMPERATURE, TOP_P, generate_variant, post, tokenizer
from age_study.common import make_env, plain, player_y, step_outcome
from anticipate.check_forecast import load_snapshots
from anticipate.planner import (
    DEFAULT_SPEED, PlanCache, landing_state, parse_plan, plan_prompt,
    plan_safe_by_forecast, should_start, thinking_turns,
)
from anticipate.forecast import danger_map
from anticipate.reflex import reflex_move, reflex_path

SEED = 7
DEV_SEEDS = range(2)  # dev seeds only; seeds 2-7 are the held-out test games
FORCE_PLAN = "\n\nTime is up. Write the plan now.\n</think>\n\n"
RESULTS = Path(__file__).resolve().parent / "results"


class _FakeTokenizer:
    def apply_chat_template(self, messages, **_):
        return messages[0]["content"] + "\n<think>"


def _fake_transport(n_moves, index):
    # The valid fixture exercises cap exhaustion and forced continuation.
    # The malformed fixture exercises a model answer that cannot be graded.
    def send(route, payload):
        if route == "/completions":
            assert payload["prompt"].endswith(FORCE_PLAN)
            answer = "Plan: " + " ".join(["D"] * n_moves)
            choice = dict(text=answer, finish_reason="stop")
            usage = dict(completion_tokens=n_moves + 2)
        elif index % 2 == 0:
            choice = dict(message={"reasoning_content": "Fixed fake reasoning."}, finish_reason="length")
            usage = dict(completion_tokens=payload["max_tokens"])
        else:
            choice = dict(message={"content": "Plan: U sideways"}, finish_reason="stop")
            usage = dict(completion_tokens=12, completion_tokens_details={"reasoning_tokens": 6})
        return dict(choices=[choice], usage=usage), None, 0.0

    return send


def _best_height(env, turns):
    """Exhaustively search all collision-free simulator moves to the deadline."""
    best = {}

    def search(current, remaining):
        if not remaining:
            return player_y(current)
        # At a given turn all collision-free paths share the same traffic.
        # Paths with the same height therefore have the same continuations.
        key = (remaining, player_y(current))
        if key not in best:
            heights = []
            for move in "USD":
                trial, collided, goal, done = step_outcome(current, move)
                if goal:
                    heights.append(9)
                elif not collided and (not done or remaining == 1):
                    height = search(trial, remaining - 1)
                    if height is not None:
                        heights.append(height)
            best[key] = max(heights, default=None)
        return best[key]

    return search(env, turns)


def _grade(snapshot, reflex_moves, landing_obs, plan, required_moves):
    env, _ = make_env(snapshot["difficulty"], snapshot["seed"], snapshot["prefix"])
    cache = PlanCache()
    result = dict(simulator_safe=None, simulator_crash_index=None, avoided_trap=False,
                  landing_matches=None, plan_moves_played=0, reflex_used_after=False,
                  reflex_moves_after=0, pending_plan={}, height_at_deadline=None,
                  best_height=None, height_vs_best=None, executed_moves=[])
    for move in reflex_moves:
        env, collided, _, done = step_outcome(env, move)
        if collided or done:
            cache.clear()
            return dict(result, status="reflex_crash_before_landing" if collided else "terminal_before_landing")
    result["landing_matches"] = plain(env.observe()) == landing_obs
    result["best_height"] = _best_height(env, required_moves)

    # Play the cached moves unchanged. If the plan runs out, resume the reflex
    # policy from the current board. At an unavoidable hazard, try U on the
    # simulator to observe the crash and stop before using the reset state.
    start_turn = env.game_turn + 1
    cache.store(start_turn, plan)
    result["pending_plan"] = cache.pending()
    for index in range(required_moves):
        move = cache.get(start_turn + index)
        if move is None:
            observation = plain(env.observe())
            move = reflex_move(player_y(env), danger_map(observation, 1), 0) or "U"
            result["reflex_used_after"] = True
            result["reflex_moves_after"] += 1
        else:
            result["plan_moves_played"] += 1
        result["executed_moves"].append(move)
        env, collided, goal, done = step_outcome(env, move)
        if collided:
            cache.clear()
            return dict(result, status="crash", simulator_safe=False, simulator_crash_index=index)
        if goal:
            height = 9
            status = "goal"
            break
        if done and index + 1 < required_moves:
            return dict(result, status="timeout_before_deadline")
    else:
        height = player_y(env)
        status = "avoided_trap"

    best = result["best_height"]
    ratio = None if best is None else height / best if best else 1.0
    return dict(result, simulator_safe=True, avoided_trap=True, status=status,
                height_at_deadline=height, height_vs_best=ratio)


def _run_case(snapshot, path, variant, budget, index, send, tok, run_id):
    observation = snapshot["observation"]
    land_in = thinking_turns(budget, DEFAULT_SPEED)
    trap_in = path["hazard_in"] - land_in
    required_moves = trap_in + 1
    n_moves = min(required_moves, 10)
    trap_lane = path["heights"][-1]
    landing = landing_state(observation, path, land_in)
    prompt = plan_prompt(landing, budget, n_moves, land_in=land_in, variant=variant)
    transport = send if send is not None else _fake_transport(n_moves, index)
    force_close_answer_max_tokens = None

    def send_and_record_limit(route, payload):
        nonlocal force_close_answer_max_tokens
        if route == "/completions":
            force_close_answer_max_tokens = payload["max_tokens"]
        return transport(route, payload)

    reply = generate_variant(
        prompt, "thinking_budget", SEED, send_and_record_limit, tok=tok, worksheet=False,
        thinking_budget=budget, force_close=FORCE_PLAN,
    )
    plan = parse_plan(reply["content"], n_moves)
    record = dict(
        run_id=run_id, mode="fake" if send is None else "model", snapshot_id=snapshot["id"],
        difficulty=snapshot["difficulty"], env_seed=snapshot["seed"], prefix=snapshot["prefix"],
        split=snapshot["split"], variant=variant, budget=budget, speed=DEFAULT_SPEED, margin=1, model=MODEL,
        temperature=TEMPERATURE, top_p=TOP_P, model_seed=SEED,
        hazard_in=path["hazard_in"], trap_lane=trap_lane, land_in=land_in,
        trap_in_from_landing=trap_in, required_moves=required_moves, n_moves=n_moves,
        landing_observation=landing, prompt=prompt, answer=reply["content"],
        thinking_tokens=reply["thinking_tokens"], answer_tokens=reply["worksheet_tokens"],
        force_close_answer_max_tokens=force_close_answer_max_tokens,
        cap_hit=reply["cap_hit"], finish_reason=reply["finish_reason"],
        answer_finish_reason=((reply["requests"][-1]["response"] or {}).get("choices") or [{}])[0]
        .get("finish_reason"),
        calls=reply["calls"], error=reply["error"], plan=plan,
        plan_length=len(plan) if plan is not None else None,
        height_vs_best=None, reflex_used_after=False, reflex_moves_after=0, forecast_safe=None,
        forecast_crash_index=None, simulator_safe=None, simulator_crash_index=None,
        avoided_trap=False, agreement=None, status="request_error" if reply["error"] else "malformed",
    )
    if plan is not None:
        record["forecast_safe"], record["forecast_crash_index"] = plan_safe_by_forecast(landing, plan)
        result = _grade(snapshot, path["moves"][:land_in], landing, plan, required_moves)
        record.update(result)
        if result["simulator_safe"] is not None:
            forecast_outcome = plan_safe_by_forecast(landing, result["executed_moves"])
            record["forecast_execution_safe"], record["forecast_execution_crash_index"] = forecast_outcome
            record["agreement"] = forecast_outcome == (
                result["simulator_safe"], result["simulator_crash_index"]
            )
    return record


def _fraction(numerator, denominator):
    return f"{numerator}/{denominator}"


def _print_table(groups):
    print("Variant  Budget  Parsed  Avoided trap  Mean height/best  Median thinking  Cap hit  Agreement")
    for variant, budget, records in groups:
        count = len(records)
        parsed = _fraction(sum(row["plan"] is not None for row in records), count)
        avoided = _fraction(sum(row["avoided_trap"] for row in records), count)
        heights = [row["height_vs_best"] for row in records if row["height_vs_best"] is not None]
        height = f"{mean(heights):.3f}" if heights else "n/a"
        thinking = [row["thinking_tokens"] for row in records if row["thinking_tokens"] is not None]
        tokens = f"{median(thinking):g}" if thinking else "n/a"
        cap = _fraction(sum(row["cap_hit"] for row in records), count)
        agreed = [row["agreement"] for row in records if row["agreement"] is not None]
        agreement = _fraction(sum(agreed), len(agreed))
        print(f"{variant:>7} {budget:>7} {parsed:>7} {avoided:>13} {height:>17} {tokens:>16} {cap:>8} {agreement:>10}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fake", action="store_true", help="Use a scripted model (default)")
    mode.add_argument("--model-url", help="Existing vLLM base URL, including /v1")
    parser.add_argument("--budgets", nargs="+", type=int, default=[1000, 2000])
    parser.add_argument("--variants", nargs="+", choices="ABC", default=list("ABC"))
    parser.add_argument("--n", type=int, default=20)
    args = parser.parse_args()
    if args.n < 1 or any(budget < 1 for budget in args.budgets):
        parser.error("--n and every budget must be positive")

    send = None
    tok = _FakeTokenizer()
    if args.model_url:
        def send(route, payload):
            return post(args.model_url, route, payload)
        tok = tokenizer()

    largest_budget = max(args.budgets)
    starts = []
    for row in load_snapshots():
        if row["seed"] not in DEV_SEEDS:
            continue
        path = reflex_path(row["observation"])
        if (path["hazard_in"] or 0) >= 3 and should_start(path["hazard_in"], largest_budget, DEFAULT_SPEED):
            starts.append((row, path))
            if len(starts) == args.n:
                break

    run_id = uuid4().hex
    RESULTS.mkdir(exist_ok=True)
    print(f"Mode: {'fake' if send is None else 'model'}")
    print(f"Snapshots selected ({len(starts)}/{args.n}, max budget {largest_budget}):")
    print("  " + ", ".join(row["id"] for row, _ in starts))
    groups = []
    failed = len(starts) != args.n
    for variant in args.variants:
        for budget in args.budgets:
            output = RESULTS / f"planner_check_{budget}.jsonl"
            records = []
            # Flush per case to retain partial runs and earlier failures.
            with output.open("a") as stream:
                for index, (row, path) in enumerate(starts):
                    record = _run_case(row, path, variant, budget, index, send, tok, run_id)
                    stream.write(json.dumps(record) + "\n")
                    stream.flush()
                    records.append(record)
            groups.append((variant, budget, records))
            failed |= any(
                row["error"] or row["agreement"] is False or row.get("landing_matches") is False
                for row in records
            )

    _print_table(groups)
    answer_limits = sorted({
        row["force_close_answer_max_tokens"] for _, _, records in groups for row in records
        if row["force_close_answer_max_tokens"] is not None
    })
    limits = ", ".join(map(str, answer_limits)) if answer_limits else "no force-close requests"
    print(f"Force-close answer max_tokens: {limits}")
    print("Records: " + ", ".join(f"anticipate/results/planner_check_{b}.jsonl" for b in args.budgets))
    for variant, budget, records in groups:
        if budget == args.budgets[0] and records:
            sample = records[0]
            ending = sample["prompt"].split("\n\nFORECAST\n", 1)[1]
            print(f"\nExample {variant} ({sample['snapshot_id']}, budget {budget})")
            print("FORECAST\n" + ending)

    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
