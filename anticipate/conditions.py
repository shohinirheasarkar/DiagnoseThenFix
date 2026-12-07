"""Shared experiment conditions, model adapters, and reference search.

Import Condition and ModelReply for play(). Tests are in
anticipate/tests/test_experiment.py. FakeModel uses no endpoint or tokenizer.
"""

from dataclasses import dataclass
from functools import lru_cache

from age_study.collect_calls import (
    DELIB_MAX_TOKENS, FAST_MAX_TOKENS, FORCE_ANSWER, MODEL, TEMPERATURE, TOP_P,
    WORKSHEET_MAX_TOKENS, generate_variant, post, split_reply, tokenizer,
)
from age_study.common import build_prompt, delay_turns, parse_action
from anticipate.check_planner import FORCE_PLAN
from anticipate.forecast import danger_map
from anticipate.planner import landing_state, parse_plan, plan_prompt, should_start, thinking_turns, warning_text

ACTIONS = "USD"
DELTAS = {"U": 1, "S": 0, "D": -1}
REFERENCES = ("reflex_only", "code_planner")
PER_TURN = ("instant", "full_thinking", "fixed_budget", "time_window")
BUDGETED = ("fixed_budget", "anticipatory")
VARIANTS = ("A", "B", "C")
MODEL_SEED = 7


@dataclass(frozen=True)
class Condition:
    name: str
    B: int | None = None
    variant: str = "A"

    def __post_init__(self):
        if self.name not in (*REFERENCES, *PER_TURN, "anticipatory"):
            raise ValueError(f"Unknown condition: {self.name}")
        if self.variant not in VARIANTS or (self.name in BUDGETED and (self.B is None or self.B < 1)):
            raise ValueError("Invalid prompt variant or thinking budget")

    def budget(self, speed):
        return speed - 1 if self.name == "time_window" else self.B

    def request(self, observation, path, speed, turn):
        if self.name in REFERENCES:
            return None
        budget = self.budget(speed)
        if self.name == "anticipatory":
            hazard = path["hazard_in"]
            if not should_start(hazard, budget, speed):
                return None
            lead = thinking_turns(budget, speed)
            landing = landing_state(observation, path, lead)
            n_moves = min(hazard - lead + 1, 10)
            prompt = plan_prompt(landing, budget, n_moves, land_in=lead, variant=self.variant)
            return Request(prompt, self.name, budget, turn + lead, n_moves)

        prompt = build_prompt(observation, thinking=self.name != "instant")
        warning = warning_text(observation, self.variant) if path["hazard_in"] is not None else ""
        if warning:
            prompt += "\n\n" + warning
        return Request(prompt, self.name, budget, turn)


@dataclass(frozen=True)
class Request:
    prompt: str
    condition: str
    budget: int | None
    intended_turn: int
    n_moves: int | None = None

    def parse(self, text):
        if self.n_moves is not None:
            return parse_plan(text, self.n_moves)
        return parse_action(text)


@dataclass(frozen=True)
class ModelReply:
    text: str
    total_tokens: int
    calls: int = 1
    prompt_tokens: int | None = 0
    error: str | None = None


def _window_caps(budget):
    # The clock counts both responses. Reserve up to the ordinary one-move
    # answer cap inside the envelope, so even force-close stays below speed.
    answer = min(FAST_MAX_TOKENS, budget // 2)
    return budget - answer, answer


class FakeModel:
    """Deterministic synthetic moves and token usage for offline execution."""

    def __call__(self, request):
        name = request.condition
        if name == "anticipatory":
            return ModelReply("Plan: " + " ".join("D" * request.n_moves), request.budget + 8, 2)
        if name == "time_window":
            return ModelReply("U", request.budget, 2 if request.budget > 1 else 1)
        if name == "fixed_budget":
            return ModelReply("U", request.budget + 2, 2)
        return ModelReply("U", DELIB_MAX_TOKENS if name == "full_thinking" else 2)


class VLLMModel:
    """Reuse the worksheet force-close implementation for capped requests."""

    def __init__(self, url):
        self.url = url.rstrip("/").removesuffix("/chat/completions")
        self.tok = tokenizer()

    def __call__(self, request):
        name = request.condition
        if name in ("instant", "full_thinking") or (name == "time_window" and request.budget == 1):
            thinking = name == "full_thinking"
            cap = DELIB_MAX_TOKENS if thinking else FAST_MAX_TOKENS
            if name == "time_window":
                cap = request.budget
            payload = dict(
                model=MODEL, temperature=TEMPERATURE, top_p=TOP_P, seed=MODEL_SEED,
                messages=[dict(role="user", content=request.prompt)], max_tokens=cap,
                chat_template_kwargs=dict(enable_thinking=thinking),
            )
            result, error, _ = post(self.url, "/chat/completions", payload)
            result = result or {}
            choice = (result.get("choices") or [{}])[0]
            _, text = split_reply(choice.get("message") or {})
            usage = result.get("usage") or {}
            tokens = usage.get("completion_tokens")
            if tokens is None and error is None:
                error = "Response missing completion token usage"
            return ModelReply(text, tokens or 0, prompt_tokens=usage.get("prompt_tokens"), error=error)

        budget = request.budget
        answer_cap = WORKSHEET_MAX_TOKENS if name == "anticipatory" else FAST_MAX_TOKENS
        if name == "time_window":
            budget, answer_cap = _window_caps(budget)

        def send(route, payload):
            if route == "/completions":
                payload = dict(payload, max_tokens=answer_cap)
            return post(self.url, route, payload)

        record = generate_variant(
            request.prompt, "thinking_budget", MODEL_SEED, send, tok=self.tok,
            worksheet=False, thinking_budget=budget,
            force_close=FORCE_PLAN if name == "anticipatory" else FORCE_ANSWER,
        )
        tokens = record["total_tokens"]
        error = record["error"]
        if tokens is None and error is None:
            error = "Response missing completion token usage"
        if name == "time_window" and tokens is not None and delay_turns(tokens, request.budget + 1):
            error = "Time-window response exceeded its requested token envelope"
        return ModelReply(record["content"], tokens or 0, record["calls"], record["prompt_tokens"], error)


def search_move(observation, horizon=6):
    """Choose the best reachable height in six steps, scoring a crash -10."""

    y = observation["state"]["player_states"]
    danger = danger_map(observation, horizon)

    @lru_cache(None)
    def score(lane, index):
        if lane == 9 or index == horizon:
            return lane
        return max(move_score(lane, index, action) for action in ACTIONS)

    def move_score(lane, index, action):
        destination = max(0, min(9, lane + DELTAS[action]))
        if destination not in (0, 9) and danger[destination][index]:
            return -10
        return score(destination, index + 1)

    return max(ACTIONS, key=lambda action: move_score(y, 0, action))
