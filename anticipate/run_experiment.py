"""Run resumable Freeway experiments with parallel model workers.

Pilot (dev seeds 0-1): python -m anticipate.run_experiment --pilot --fake --variant A
Final (test seeds 2-7): python -m anticipate.run_experiment --final --model-url URL --variant A
Add --count to print the case count and a token upper bound without running.
Offline checks: python -m unittest -v anticipate.tests.test_experiment
"""

import argparse
import fcntl
import hashlib
import json
import random
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import product
from pathlib import Path

from age_study.collect_calls import DELIB_MAX_TOKENS, MODEL, TEMPERATURE, TOP_P
from anticipate.check_forecast import load_snapshots
from anticipate.conditions import BUDGETED, MODEL_SEED, PER_TURN, REFERENCES, VARIANTS, Condition, FakeModel, VLLMModel
from anticipate.play import play, score
from anticipate.reflex import reflex_path

SCHEMA = 2
DIFFICULTIES = ("E", "H")
BUDGETS = (1000, 2000)
SPEEDS = (1000, 250)
PILOT_SEEDS = (0, 1)
FINAL_SEEDS = (2, 3, 4, 5, 6, 7)
PILOT_FROZEN, FINAL_FROZEN = 12, 100
PILOT_LIVE_TURNS, FINAL_LIVE_TURNS = 20, 100
SELECT_SEED = 473
MODES = ("live", "frozen")  # live first: the longest cases start earliest


def hazard_snapshots(seeds, limit):
    """Saved states whose reflex path hits a trap, spread evenly across games."""
    by_game = defaultdict(list)
    for row in load_snapshots():
        if row["seed"] in seeds and reflex_path(row["observation"])["hazard_in"] is not None:
            by_game[(row["difficulty"], row["seed"])].append(row)
    rng = random.Random(SELECT_SEED)
    queues = []
    for game in sorted(by_game):
        rows = sorted(by_game[game], key=lambda row: row["id"])
        rng.shuffle(rows)
        queues.append(rows)
    picked = []
    while len(picked) < limit and any(queues):
        for rows in queues:
            if rows and len(picked) < limit:
                picked.append(rows.pop())
    return sorted(picked, key=lambda row: row["id"])


def cases(*, final, backend, variants):
    seeds = FINAL_SEEDS if final else PILOT_SEEDS
    speeds, budgets = (SPEEDS, BUDGETS) if final else ((1000,), (1000,))
    snapshots = hazard_snapshots(seeds, FINAL_FROZEN if final else PILOT_FROZEN)
    live_turns = FINAL_LIVE_TURNS if final else PILOT_LIVE_TURNS
    starts = {
        "frozen": [(row, _digest(row)) for row in snapshots],
        "live": [(dict(difficulty=difficulty, seed=seed), None)
                 for difficulty, seed in product(DIFFICULTIES, seeds)],
    }
    conditions = [Condition(name) for name in REFERENCES]
    for variant in variants:
        conditions.extend(Condition(name, variant=variant) for name in PER_TURN if name not in BUDGETED)
        conditions.extend(Condition(name, B, variant) for name, B in product(BUDGETED, budgets))
    for mode, condition, speed in product(MODES, conditions, speeds):
        for start, digest in starts[mode]:
            config = dict(
                schema=SCHEMA, backend=backend, difficulty=start["difficulty"], seed=start["seed"],
                snapshot=start.get("id"), mode=mode,
                prefix=start.get("prefix", "") if mode == "frozen" else "",
                condition=condition.name, B=condition.budget(speed), variant=condition.variant, speed=speed,
                max_turns=10 if mode == "frozen" else live_turns, model=MODEL, model_seed=MODEL_SEED,
                temperature=TEMPERATURE, top_p=TOP_P,
            )
            if mode == "frozen":
                config["snapshot_sha256"] = digest
            yield config, condition, start


def token_upper_bound(config):
    """Clock-bound ceiling: thinking cannot outrun speed tokens per turn, plus one full call."""
    if config["condition"] in REFERENCES:
        return 0
    if config["condition"] == "instant":
        return 8 * config["max_turns"]
    return config["max_turns"] * config["speed"] + DELIB_MAX_TOKENS


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _run_case(case_id, config, condition, start, model):
    record = dict(case_id=case_id, config=config, status="failed", rows=[])
    try:
        rows = play(condition, start, config["mode"], config["speed"], config["max_turns"],
                    config["seed"], model=model)
        record["rows"] = rows
        errors = [row["job"]["error"] for row in rows if row["job"] and row["job"]["error"]]
        if errors:
            record["error"] = errors[0]
        else:
            record.update(status="finished", score=score(rows, config["mode"]))
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def _summary_record(row):
    # Each JSONL row retains its complete trace. Keep only aggregates in memory
    # so a resumed full-grid run need not hold every prior action row.
    return dict(
        config=row["config"], score=row["score"],
        calls=sum(turn["model_calls"] for turn in row["rows"]),
        tokens=sum(turn["tokens"] for turn in row["rows"]),
    )


def _read_completed(stream):
    """Retain good lines and permit resuming after a partial trailing write."""
    completed = {}
    stream.seek(0)
    last_line = ""
    for line_number, line in enumerate(stream, 1):
        last_line = line
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if line.strip():
                print(f"Unreadable JSONL record at line {line_number}; retained, not counted")
            continue
        if row.get("status") == "finished":
            completed[row["case_id"]] = _summary_record(row)
    if last_line and not last_line.endswith("\n"):
        stream.write("\n")
        stream.flush()
    return completed


def run(cases_to_run, output, *, workers, model, deadline=None):
    """Append each attempt and skip IDs whose finished rows already exist.

    Results are written as they complete (resume keys on case_id, not order).
    After `deadline` (epoch seconds) no new case starts; running ones finish.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        completed = _read_completed(stream)
        requested = set()
        skipped = failed = 0

        def jobs():
            nonlocal skipped
            for config, condition, start in cases_to_run:
                case_id = _digest(config)
                if case_id in requested:
                    continue
                requested.add(case_id)
                if case_id in completed:
                    skipped += 1
                else:
                    yield case_id, config, condition, start

        remaining = iter(jobs())
        with ThreadPoolExecutor(max_workers=workers) as pool:
            def submit_next():
                if deadline is not None and time.time() > deadline:
                    return None
                job = next(remaining, None)
                return None if job is None else pool.submit(_run_case, *job, model)

            active = set()
            for _ in range(workers):
                future = submit_next()
                if future is None:
                    break
                active.add(future)
            while active:
                done, active = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    row = future.result()
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    if row["status"] == "finished":
                        completed[row["case_id"]] = _summary_record(row)
                    else:
                        failed += 1
                    following = submit_next()
                    if following is not None:
                        active.add(following)
        if deadline is not None and time.time() > deadline:
            print("Time limit reached: stopped starting new cases")
        return [row for key, row in completed.items() if key in requested], skipped, failed


def print_summary(records, *, skipped, failed):
    counts = defaultdict(lambda: defaultdict(int))
    for row in records:
        config, result = row["config"], row["score"]
        group = counts[config["condition"]]
        mode = config["mode"]
        group[mode] += 1
        for key, value in result.items():
            if value is not None:
                group[key] += value
        group["calls"] += row["calls"]
        group["tokens"] += row["tokens"]
    print(f"Finished: {len(records)} (resumed: {skipped}); failed attempts: {failed}")
    print("Condition        Frozen  Mean gain  Live  Goals  Goal turns  Max height  Crashes    Calls     Tokens")
    for name, group in sorted(counts.items()):
        gain = group["height_gained"] / max(1, group["frozen"])
        goals = f'{group["reached_goal"]}/{group["live"]}'
        goal_turns = (f'{group["turns_to_goal"] / group["reached_goal"]:.2f}'
                      if group["reached_goal"] else "-")
        max_height = group["max_height"] / max(1, group["live"])
        print(f'{name:16} {group["frozen"]:6} {gain:10.2f} {group["live"]:5} {goals:>6} '
              f'{goal_turns:>11} {max_height:11.2f} {group["crashes"]:8} '
              f'{group["calls"]:8} {group["tokens"]:10}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_mutually_exclusive_group(required=True)
    stages.add_argument("--pilot", action="store_true")
    stages.add_argument("--final", action="store_true")
    backends = parser.add_mutually_exclusive_group()
    backends.add_argument("--fake", action="store_true")
    backends.add_argument("--model-url")
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--workers", type=int, default=96)
    parser.add_argument("--max-hours", type=float, default=3.0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--count", action="store_true", help="print case count and token bound, then exit")
    args = parser.parse_args()
    if args.workers < 1 or args.max_hours <= 0:
        parser.error("--workers and --max-hours must be positive")
    stage = "final" if args.final else "pilot"
    backend = "fake" if args.fake else "vllm"
    grid = list(cases(final=args.final, backend=backend, variants=[args.variant]))
    if args.count:
        llm = [c for c, _, _ in grid if c["condition"] not in REFERENCES]
        print(f"Cases: {len(grid)} ({len(llm)} use the model); frozen states: "
              f"{len({c['snapshot'] for c, _, _ in grid if c['mode'] == 'frozen'})}; "
              f"live games: {len({(c['difficulty'], c['seed']) for c, _, _ in grid if c['mode'] == 'live'})}")
        print(f"Generated-token upper bound: {sum(token_upper_bound(c) for c, _, _ in grid) / 1e6:.1f}M")
        return 0
    if not args.fake and not args.model_url:
        parser.error("use --fake or --model-url")
    model = FakeModel() if args.fake else VLLMModel(args.model_url)
    output = args.out or Path(f"anticipate/results/experiment_{stage}_{backend}.jsonl")
    deadline = time.time() + 3600 * args.max_hours
    records, skipped, failed = run(grid, output, workers=args.workers, model=model, deadline=deadline)
    print_summary(records, skipped=skipped, failed=failed)
    return int(bool(failed))


if __name__ == "__main__":
    raise SystemExit(main())
