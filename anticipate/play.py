"""Run one Freeway condition with a token-driven logical clock.

Import play(condition, start, mode, speed, max_turns, seed). By default the
model is fake; a real adapter can be injected explicitly. Tests are in
anticipate/tests/test_experiment.py.
"""

from dataclasses import dataclass

from age_study.common import delay_turns, plain, player_y
from anticipate.conditions import FakeModel, ModelReply, Request, search_move
from anticipate.forecast import danger_map
from anticipate.make_snapshots import open_start
from anticipate.planner import PlanCache
from anticipate.reflex import reflex_move, reflex_path


@dataclass(frozen=True)
class _Job:
    request: Request
    answer: ModelReply
    due: int


def play(condition, start, mode, speed, max_turns, seed, *, model=None):
    """Return action rows. Each turn is the pre-action simulator game_turn."""
    if mode not in ("frozen", "live") or speed < 2 or max_turns < 1:
        raise ValueError("Expected frozen/live mode, speed >= 2, and a positive horizon")
    if mode == "frozen" and "observation" not in start:
        raise ValueError("Frozen mode needs a saved observation")
    prefix = start["prefix"] if mode == "frozen" else ""
    env, actual = open_start(start["difficulty"], seed, prefix, actual_seed=start.get("actual_seed"))
    if mode == "frozen" and plain(env.observe()) != start["observation"]:
        raise ValueError("Snapshot differs from its simulator replay")

    model = FakeModel() if model is None else model
    pending = None
    cache = PlanCache()
    plan_end = -1
    rows = []
    horizon = min(max_turns, 10 if mode == "frozen" else 100)

    for offset in range(horizon):
        turn = env.game_turn
        observation = plain(env.observe())
        y = player_y(env)
        path = reflex_path(observation)
        action, source = None, "reflex"
        ready, dropped, job_record, model_error = False, 0, None, None
        events = []

        def land(job, current_action):
            nonlocal ready, dropped, plan_end
            parsed = job.request.parse(job.answer.text)
            if parsed is None:
                events.append("malformed_reply")
                return current_action
            if job.request.n_moves is None:
                if current_action is not None:
                    events.append("same_turn_action_dropped")
                    return current_action
                return parsed

            # A plan targets the board named in its prompt. An early response
            # waits in the cache; a late one loses all elapsed action slots.
            intended = job.request.intended_turn
            late = min(len(parsed), max(0, turn - intended))
            dropped += late
            if late:
                events.append("late_plan_moves_dropped")
            if late < len(parsed):
                cache.store(intended + late, parsed[late:])
                plan_end = intended + len(parsed) - 1
                ready = True
            return current_action

        # Land prior work before submitting the next job. A delayed one-move
        # job frees its request slot this turn and keeps priority for the action.
        if pending is not None and pending.due <= turn:
            events.append("job_landed")
            action = land(pending, action)
            pending = None

        if pending is None and turn > plan_end:
            request = condition.request(observation, path, speed, turn)
            if request is not None:
                answer = model(request)
                delay = delay_turns(answer.total_tokens, speed)
                model_error = answer.error
                if condition.name == "time_window" and delay:
                    model_error = model_error or "Time-window answer landed after its call turn"
                job_record = dict(call_turn=turn, landing_turn=turn + delay,
                                  intended_turn=request.intended_turn, delay=delay,
                                  tokens=answer.total_tokens, model_calls=answer.calls,
                                  prompt_tokens=answer.prompt_tokens, response=answer.text,
                                  n_moves=request.n_moves, error=model_error)
                if model_error is None:
                    job = _Job(request, answer, turn + delay)
                    if delay:
                        pending = job
                    else:
                        events.append("job_landed")
                        action = land(job, action)

        cached = cache.get(turn)
        if cached is not None:
            action, source = cached, "plan"
        elif action is not None:
            source = "llm"
        elif condition.name == "code_planner":
            action, source = search_move(observation), "search"
        else:
            # When every move crashes, use the same deterministic fallback
            # across conditions and let the live simulator perform its reset.
            action = reflex_move(y, danger_map(observation, 1), 0) or "U"

        _, done, _, crash = env.step(action)
        goal = bool(done and action == "U" and y == 8)
        if crash or done or offset + 1 == horizon or model_error:
            dropped += sum(scheduled > turn for scheduled in cache.pending())
            if pending is not None:
                events.append("pending_job_cancelled")
            cache.clear()
            plan_end = -1
            pending = None

        rows.append(dict(
            seed=seed, actual_seed=actual, mode=mode, condition=condition.name,
            B=condition.budget(speed), variant=condition.variant, speed=speed, turn=turn,
            height=9 if goal else player_y(env), height_before=y,
            action=action, source=source, crash=bool(crash), goal=goal,
            tokens=job_record["tokens"] if job_record else 0,
            model_calls=job_record["model_calls"] if job_record else 0,
            job_pending=pending is not None, hazard_in=path["hazard_in"],
            plan_ready=ready, plan_dropped=dropped, job=job_record, events=events,
        ))
        if done or model_error:
            break
    return rows


def score(rows, mode):
    """Summarize a played trajectory with its mode's outcomes."""
    final = rows[-1]
    crashes = sum(row["crash"] for row in rows)
    if mode == "frozen":
        return dict(height_gained=final["height"] - rows[0]["height_before"], crashes=crashes)
    return dict(
        reached_goal=final["goal"], turns_to_goal=len(rows) if final["goal"] else None,
        crashes=crashes, max_height=max(row["height"] for row in rows),
    )
