"""Step 1: save decision states (no model calls).

Scripted rollouts (greedy-safe with random exploration) on Freeway E and H,
env seeds 0-7. Each snapshot stores how to rebuild the exact state
(difficulty, seed, action prefix), the observation the model will see, and
deployable complexity features. Splits are by env seed, so near-duplicate
states from one start never cross splits.

    python -m age_study.build_snapshots --out age_study/data/snapshots.jsonl
"""
import argparse
import json
import random
from pathlib import Path

from age_study.common import (DIFFICULTY_ENV, build_prompt, complexity_features, greedy_safe_action,
                              make_env, plain, player_y, split_of)


def rollout_snapshots(difficulty, seed, rollout, rng, every, max_turn, eps, *, env_factory=None):
    env, actual = (env_factory or make_env)(difficulty, seed)
    prefix, out = "", []
    while not env.terminal and env.game_turn < max_turn:
        y = player_y(env)
        if env.game_turn % every == 0 and 0 <= y <= 8:
            obs = plain(env.observe())
            out.append(dict(
                difficulty=difficulty, env_id=DIFFICULTY_ENV[difficulty], seed=seed,
                actual_seed=actual, rollout=rollout, prefix=prefix,
                turn=env.game_turn, y=y, observation=obs,
                features=complexity_features(obs),
                prompt_fast=build_prompt(obs, thinking=False),
                prompt_deliberate=build_prompt(obs, thinking=True),
                dyn_key=json.dumps([env.pos, plain(env.cars)])))
        a = rng.choice("UUDS") if rng.random() < eps else greedy_safe_action(env)
        _, done, _, _ = env.step(a)
        prefix += a
        if done:
            break
    return out


def build(per_source, rollouts, every, max_turn, eps, seed, *,
          env_seeds=range(8), env_factory=None, split_for=split_of):
    rng = random.Random(seed)
    records = []
    for difficulty in ("E", "H"):
        for env_seed in env_seeds:
            pool, seen = [], set()
            for r in range(rollouts):
                for rec in rollout_snapshots(difficulty, env_seed, r, rng, every, max_turn, eps, env_factory=env_factory):
                    if rec["dyn_key"] not in seen:
                        seen.add(rec["dyn_key"])
                        pool.append(rec)
            rng.shuffle(pool)
            # Round-robin over player lanes so the set is not all y=0 states.
            by_y = {}
            for rec in pool:
                by_y.setdefault(rec["y"], []).append(rec)
            chosen = []
            while len(chosen) < per_source and any(by_y.values()):
                for y in sorted(by_y):
                    if by_y[y] and len(chosen) < per_source:
                        chosen.append(by_y[y].pop())
            for rec in chosen:
                rec.pop("dyn_key")
                rec["split"] = split_for(env_seed)
                rec["source"] = f"{difficulty}-s{env_seed}-r{rec['rollout']}"
                rec["id"] = f"{difficulty}-s{env_seed}-t{rec['turn']}-{len(records)}"
                records.append(rec)
            print(f"{difficulty} seed {env_seed}: {len(pool)} unique, kept {len(chosen)}")
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="age_study/data/snapshots.jsonl")
    ap.add_argument("--per-source", type=int, default=25)
    ap.add_argument("--rollouts", type=int, default=4)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--max-turn", type=int, default=50)  # leaves room for delay + horizon
    ap.add_argument("--eps", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=473)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; choose a new path")
    out.parent.mkdir(parents=True, exist_ok=True)
    recs = build(args.per_source, args.rollouts, args.every, args.max_turn, args.eps, args.seed)
    with out.open("w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    from collections import Counter
    print(len(recs), "snapshots", Counter(r["split"] for r in recs))


if __name__ == "__main__":
    main()
