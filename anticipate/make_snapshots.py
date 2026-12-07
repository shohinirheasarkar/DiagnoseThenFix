"""Build held-out snapshot manifests without displaying observations.

Run python -m anticipate.make_snapshots --seed-map PATH. PATH must enumerate
actual simulator seeds for E and H, keyed by selector strings "8" to "15".
The runner validates this same manifest. Tests are in tests/test_experiment.py
inside anticipate.
"""

import argparse
import json
import os
import tempfile
from pathlib import Path

from age_study.build_snapshots import build
from age_study.common import make_env

FINAL_SEEDS = tuple(range(8, 16))
DIFFICULTIES = ("E", "H")
TEST_SNAPSHOTS = Path(__file__).resolve().parent / "data" / "test_snapshots.jsonl"
SNAPSHOT_CONFIG = dict(per_source=25, rollouts=4, every=2, max_turn=50, eps=0.3, seed=473)


def load_seed_map(path):
    """Validate explicit unseen actual seeds without initializing any boards."""
    from realtimegym.environments.freeway import seed_mapping

    with Path(path).open() as source:
        mapping = json.load(source)
    selectors = {str(seed) for seed in FINAL_SEEDS}
    if set(mapping) != set(DIFFICULTIES) or any(set(row) != selectors for row in mapping.values()):
        raise ValueError("Seed map must contain E and H, each with selectors 8 through 15")
    actual = [value for row in mapping.values() for value in row.values()]
    if any(type(value) is not int or not 0 <= value < 2**32 for value in actual):
        raise ValueError("Actual seeds must be unsigned 32-bit integers")
    pinned = {value for row in seed_mapping.values() for value in row.values()}
    if len(set(actual)) != len(actual) or set(actual) & pinned:
        raise ValueError("Actual seeds must be distinct and disjoint from the pinned seed map")
    return mapping


def open_start(difficulty, seed, prefix="", *, actual_seed=None):
    """Replay a pinned start or an explicitly mapped held-out start."""
    if seed not in FINAL_SEEDS:
        return make_env(difficulty, seed, prefix)

    # The pinned setup function selects the difficulty solely by looking up
    # a raw seed, then creates this same class with rendering disabled.
    from realtimegym.environments.freeway import FreewayEnv

    if actual_seed is None:
        raise ValueError("A held-out start requires an explicit actual_seed")
    env = FreewayEnv()
    env.set_seed(actual_seed)
    env.reset()
    for move in prefix:
        if env.step(move)[1]:
            raise ValueError("prefix ends the episode")
    return env, actual_seed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-map", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=TEST_SNAPSHOTS)
    args = parser.parse_args()
    mapping = load_seed_map(args.seed_map)
    if args.out.exists():
        parser.error(f"{args.out} already exists")
    records = build(
        **SNAPSHOT_CONFIG, env_seeds=FINAL_SEEDS, split_for=lambda _: "test",
        env_factory=lambda difficulty, seed: open_start(
            difficulty, seed, actual_seed=mapping[difficulty][str(seed)],
        ),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Publish a complete file only. An interrupted run must never leave a
    # partial snapshot file that the unattended launcher would try to reuse.
    with tempfile.TemporaryDirectory(dir=args.out.parent) as scratch:
        staged = Path(scratch) / args.out.name
        with staged.open("w") as output:
            for row in records:
                output.write(json.dumps(row) + "\n")
        os.link(staged, args.out)
    print(f"Total snapshots: {len(records)}")


if __name__ == "__main__":
    main()
