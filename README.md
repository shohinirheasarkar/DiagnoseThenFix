# Reasoning Effort in Dynamic Environments

An LLM can improve a decision by thinking longer, but its observation can become
stale while the world changes. We investigate when an agent should act, think
longer, or look again. Current work is a preliminary Freeway pilot, not an
implemented freshness-aware controller or a validated routing benchmark.

## Install

```sh
git clone https://github.com/Nav1919/ReasoningEffortInDynamicEnvironments.git
cd ReasoningEffortInDynamicEnvironments
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-freeway.txt
```

The exercised setup is macOS, Python **3.13.2**, pygame 2.6.1, and RealtimeGym
revision `3d5b3ef37dafee25ca2e8d2e8d71f5fe842eda7b`.
`requirements-freeway.txt` installs that source revision and the captured
`requirements-lock.txt` package versions. Git and Python are prerequisites.
The lock file is a snapshot of the working environment, not a minimal dependency
list. Installation into a fresh temporary virtual environment on the same Mac,
followed by all 11 tests and offline reproduction commands, passed. Other machines
and operating systems have not been verified.
See [setup](docs/freeway_setup.md) and [interface](docs/freeway_interface.md).

## Start offline

From the repository root, with the virtual environment activated:

```sh
python run_scripted_freeway.py
python freeway_study.py summarize --output evidence/freeway_20261008
python replay_freeway.py evidence/freeway_20261008/live_01_seed0_tick2.json.gz
python -m unittest test_model_freeway.py test_freeway_study.py test_reproducibility.py
```

Run every offline check with `python -m unittest discover -v`.
The tests replay all 15 saved games, rebuild the result tables, check saved-file
checksums, and reject damaged game records. See [testing](docs/testing.md).

The baseline always moves up and prints a timestamped `logs/scripted_freeway_*.json`
path. On the pinned setup, seed 0 times out after 100 turns with 25 collisions.
The summary command rebuilds CSV/JSON tables **from saved records**, including
0/5, 2/5, and 2/5 crossings at 1-, 2-, and 4-second intervals. It needs the simulator
for retrospective collision labels, but makes no model calls. Replay executes
saved actions in the simulator and compares every observation, score, collision,
and terminal flag. The example verifies 48 turns and 6 collisions. It does not
recreate the original wall-clock timing or model outputs.

## Bounded no-LLM smoke runner

The separate [smoke setup](docs/freeway-setup.md) describes a ten-step fixed-action
JSONL runner with source-hash checks. Its minimal selected-source dependencies are
in `requirements-freeway-smoke.txt`; use a separate environment from the full
installation above because its historical NumPy pin differs.

| Path | Purpose and check |
|---|---|
| `scripts/freeway_smoke.py` | Bounded fixed-action runner: `python scripts/freeway_smoke.py --output NEW.jsonl`; see pinned smoke setup |
| `tests/test_freeway_smoke.py` | Settings/API checks and independent-process replay: `python -m unittest discover -s tests -v` |
| `requirements-freeway-smoke.txt` | Minimal selected-source NumPy/pygame pins; does not install upstream source |
| `docs/freeway-setup.md` | Historical Linux setup, API semantics, provenance and limits |
| `artifacts/freeway/` | Original ten-step JSONL sample and verification manifest |

The historical smoke evidence and seven-test result remain unchanged. This runner
is separate from the asynchronous model runner and saved pilot above; its short
repeatability check does not establish model quality. Run the smoke tests explicitly:
root-level unittest discovery does not recurse into this non-package `tests/` folder.

## Replay decision-model traces

Open a saved decision-model experiment in a step-by-step pygame dashboard:

```sh
python -m decision_model_experiments.replay logs/both_test.json
```

Replace the filename with your actual `experiment_runner` log. Use Left/Right
for steps, B for the board before/after the action, and Space for playback.
Scroll the tabs to inspect exact saved prompts, revealed/full observer reasoning,
outputs, errors and observations. Replay verifies the saved Freeway transitions
first and makes no model calls. Add `--verify-only` to check without a window.
See [replay controls and verification limits](decision_model_experiments/replay.md).

## Compare agents on matched seeds

One game is still one `experiment_runner` command. The suite runs each selected
agent on the same environment seeds, leaves those episode logs in `logs/`, and
writes the comparison to a new results folder. Scores in one group share an
environment seed. The model sampling seed stays fixed across agents.

```sh
python -m decision_model_experiments.experiment_runner \
    --state --seed 0 --no-render --log-path logs/state_seed0.json
python -m decision_model_experiments.experiment_runner \
    --reasoning --seed 0 --no-render --log-path logs/reasoning_actor_seed0.json
python -m decision_model_experiments.experiment_runner \
    --reasoning --thinking off --seed 0 --no-render \
    --log-path logs/qwen8b_direct_seed0.json
python -m decision_model_experiments.experiment_runner \
    --observer --qwen-actor --observer-tokens 32 --time-pressure 8 \
    --seed 0 --no-render --log-path logs/observer_qwen8b_seed0.json
python -m decision_model_experiments.run_experiment_suite \
    --seeds 0 1 2 --no-render \
    --results-dir results/decision_model_suite_01
```

`--reasoning` is `qwen3:8b` alone. The environment waits for each move.
`--thinking off` is that same model with no reasoning trace and a
one-letter budget. `--observer --qwen-actor` shows that model's own
reasoning under `--time-pressure` and lets `qwen3:8b` choose the move
from the revealed prefix. The suite does not include the reasoning actor
unless `--experiments reasoning` is set.

The results folder contains player y over time, final scores grouped by seed,
and a side-by-side move distribution for each seed.

### How to Navigate this Repo

- [Decision-model replay](decision_model_experiments/replay.py) loads and verifies
  saved episodes; [pygame debugger](decision_model_experiments/replay_gui.py)
  displays the existing Freeway board alongside the saved agent trace.
- [Replay tests](tests/test_decision_replay.py) cover replay integrity, failed runs,
  prompt fidelity, navigation and headless GUI rendering.
- [Replay handoff](decision_model_experiments/replay-handoff.md) records the task
  contract, actual checks, evidence and remaining review work.
- [Actor](decision_model_experiments/actor_agent.py) chooses U, D, or S
  from the runner-built context with the System One model.
  [Reasoning actor](decision_model_experiments/reasoning_actor_agent.py)
  uses the Qwen reasoning model on that same context and returns one move
  per step. The runner waits for it (`--reasoning`).
- [Advisor](decision_model_experiments/advisor_agent.py) writes a short final
  answer about Freeway mechanics and failure modes. The runner shows that
  answer, not the reasoning trace. [Generic advisor](decision_model_experiments/generic_advisor_agent.py)
  returns one fixed advice string and makes no model call.
  [Domain knowledge](decision_model_experiments/domain_knowledge.py) returns
  one fixed knowledge-work framing of that same advice (`--domain`) and
  makes no model call.
- [Experiment suite](decision_model_experiments/run_experiment_suite.py) runs
  each agent on the same environment seeds and writes player y, same-seed
  scores, and move distributions under `results/`. Episode logs stay in `logs/`.
  Tests: `tests/test_run_experiment_suite.py`.

## Smallest model check

Install [Ollama](https://docs.ollama.com/quickstart), open its application (or use
`ollama serve` in a separate terminal), and obtain the exact
[model tag](https://ollama.com/library/qwen3:4b-q4_K_M):

```sh
ollama pull qwen3:4b-q4_K_M
python freeway_study.py smoke --output logs/smoke_01
```

The download is only needed once; it was not performed during publication.
The smoke command sends **one frozen-state request**, saves metadata and the full
response in `logs/smoke_01/smoke.json`, and exits unsuccessfully if it is invalid.
Use a new folder for another attempt. It is a connectivity/action-format check,
not a live episode or evidence of policy quality.

For one live episode (up to about 100 seconds at one second per turn):

```sh
python run_model_freeway.py --prompt progress --board full --thinking off --seed 0 --model-seed 0 --tick-seconds 1
```

The runner prints its `logs/model_freeway_*.json` path. To replay it, pass that
actual filename to `python replay_freeway.py`. No API key or paid service is used.
Avoid concurrent model runs. `python test_local_model.py` is the older arithmetic
connection comparison; it makes two calls, including a potentially slow thinking-on call.

## How the live runner works

Observation Ã¢â€ â€™ model request in a worker Ã¢â€ â€™ game ticks continue Ã¢â€ â€™ strict response
parsing Ã¢â€ â€™ action at the next tick Ã¢â€ â€™ JSON log Ã¢â€ â€™ summary Ã¢â€ â€™ optional action replay.
This is **asynchronous inference**: traffic moves while the model computes.
Only one request is pending at a time. While waiting the action is **S** (stay),
which can still result in a collision. Each ready action is consumed once.

Defaults: `original` prompt, `full` board, thinking off, 1-second ticks,
environment seed 0, model sampling seed 0, `qwen3:4b-q4_K_M`, temperature 0.6,
4096 context tokens and 2048 generated tokens. `progress` adds crossing guidance;
`structured` removes the text drawing; `progress_source` separately corrects
mechanics wording and was not used in the saved comparison.

A seed is a repeatable initialization choice. Environment seeds 0Ã¢â‚¬â€œ4 map to
1000, 1001, 1002, 1003, 1013. The model sampling seed controls sampling separately;
it does not make asynchronous trajectories deterministic. Invalid, truncated,
or failed responses are saved with a null parsed action and an explicit S fallback.
Late responses are retained but cannot act after termination. Warm-up is logged
separately from decision latency. A completed episode is not necessarily a crossing.

## Files and evidence

| File | Purpose and check |
|---|---|
| `run_scripted_freeway.py` | Offline always-up baseline; replay verifies transitions |
| `test_local_model.py` | Two-call arithmetic connection probe; requires Ollama |
| `run_model_freeway.py` | Live model runner; `test_model_freeway.py` checks parsing/prompt isolation |
| `diagnose_freeway.py` | Earlier four-state diagnostic; requires Ollama |
| `freeway_study.py` | Situation generation, one-call smoke, study orchestration and summaries; `test_freeway_study.py` |
| `replay_freeway.py` | Offline saved-action verification; `test_reproducibility.py` |
| `test_reproducibility.py` | All 15 episode replays and relocated summary regeneration |
| `test_evidence_integrity.py` | Saved-file checksums and rejection of damaged replay records |
| `decision_model_experiments/models.py` | Local LLM calls for the decision-model experiment (observer `call_reasoning_model` via Ollama chat, default `qwen3:8b`; actor `call_decision_model` via `/v1/systemone`, default `d1`, choices U/D/S); `tests/test_decision_models.py` |
| `decision_model_experiments/observer_agent.py` | Reasoning-only Freeway observer (`think(observation) -> str`); the runner reveals thinking and content; `tests/test_observer_agent.py` |
| `decision_model_experiments/advisor_agent.py` | Freeway advisor (`advise(observation) -> str`); final answer only, reasoning on or off via `thinking`; `tests/test_advisor_agent.py` |
| `decision_model_experiments/generic_advisor_agent.py` | Fixed Freeway advice string, no model call (`advise(observation) -> str`); `tests/test_generic_advisor_agent.py` |
| `decision_model_experiments/domain_knowledge.py` | Fixed knowledge-work framing of the same advice, no model call (`advise(observation) -> str`); runner flag `--domain`; `tests/test_domain_knowledge.py` |
| `decision_model_experiments/actor_agent.py` | System One actor (`act(context) -> U/D/S` via `d1`); strict parse with fallback `S`; does not know the experiment; `tests/test_actor_agent.py` |
| `decision_model_experiments/reasoning_actor_agent.py` | Qwen actor (`act(context) -> U/D/S` via `call_reasoning_model`, default `qwen3:8b`); one move per step while the runner waits; `--reasoning` thinks, `--thinking off` answers with the letter only; `tests/test_reasoning_actor_agent.py` |
| `decision_model_experiments/experiment_runner.py` | Discrete Freeway episode runner: CLI (`--state`, `--advisor`, `--observer`, `--generic`, `--domain`, `--reasoning`), sprite-free pygame window (default on; `--no-render` to disable), token-reveal loop, and one JSON log per episode; `python -m decision_model_experiments.experiment_runner --help`; `tests/test_experiment_runner.py` |
| `decision_model_experiments/run_experiment_suite.py` | Matched suite: each agent on the same environment seeds. Episode logs stay in `logs/`; player y, same-seed scores, and per-seed move distributions go to a new results folder. `python -m decision_model_experiments.run_experiment_suite --help`; `tests/test_run_experiment_suite.py` |
| `evidence/freeway_20261008/` | Compact published records, metadata, source snapshots and summaries; [inventory](evidence/freeway_20261008/README.md) |
| `docs/freeway_timing_study.md` | Protocol, measured pilot findings and limitations |
| `docs/freeway_diagnosis.md` | Earlier local audit; referenced ignored logs are not all published |
| `docs/weekly-tracker.md` | Planned work and evidence-linked progress |

**Three different operations:** summary regeneration reads saved records; replay
runs saved actions; rerunning inference asks the model for new choices. Neither
offline operation guarantees identical outputs from fresh model calls.
The saved pilot has 135 fixed-state responses and 15 live episodes. It is small,
has no held-out validation, and does not establish a controller improvement.
Slower ticks change both elapsed time and timing information in the prompt.
Prompt mechanics are simplified, and the model often fails even on frozen states.
No tutorial notebooks or completed final report are included.

PR #5 proposes a separate offline schema with split/mode validation. Integration
is deferred: these historical pilot logs predate that schema and were not collected
with its proposed held-out protocol. This PR does not adopt or merge that work.

Agent contributors should follow [AGENTS.md](AGENTS.md). Orchestration and deployment are managed outside this research repository.

## How to Navigate this Repo

[Freeway traffic forecasts](anticipate/forecast.py) predict car positions and lane
occupancy from an observation. Run the CPU-only snapshot comparison with
`python -m anticipate.check_forecast` and its tests with
`python -m unittest -v anticipate.tests.test_forecast`.

[Freeway reflex policy](anticipate/reflex.py) chooses the first safe move in
U, S, D order. Run `python -m anticipate.check_reflex` for the simulator
comparison and `python -m unittest -v anticipate.tests.test_reflex` for unit
tests. Run `python -m anticipate.visualize` in the existing Matplotlib
environment to print sample paths and render PNGs in `anticipate/figures/`.

[Freeway landing-state planner](anticipate/planner.py) builds a plan prompt
for the board the player is forecast to face after thinking. Run
`python -m anticipate.check_planner --fake` for the CPU-only pipeline check
and `python -m unittest -v anticipate.tests.test_planner` for unit tests.
The checker writes per-case records under `anticipate/results/`.

[Freeway timing experiment](anticipate/run_experiment.py) compares reflex,
search, and model timing using the same saved starts and logical token clock.
The hypothesis is that hazard-triggered planning improves height gain or
crossing outcomes under delay. Run the CPU-only pilot with
`python -m anticipate.run_experiment --fake --pilot` and the clock and
resume tests with `python -m unittest -v anticipate.tests.test_experiment`.
Dev seeds 0–1 are for the pilot and prompt-variant choice (`check_planner`);
seeds 2–7 (E and H, 12 games) are the held-out test. Frozen starts are saved
states where the reflex path hits a trap (100 for the final, spread evenly
across games). The final grid is one prompt variant, budgets 1,000 and 2,000,
speeds 1,000 and 250, frozen (10 turns) and live (up to 100 turns) modes.
`--count` prints the case count and a generated-token upper bound (~28M).
On the pod: `bash anticipate/run_all.sh HTTPS_REPO BRANCH RUN_DIR MAX_HOURS VARIANT`
with `GITHUB_TOKEN` exported; it publishes results and never stops the pod.

Stage A development inputs: `freeway_observations.py` previews six equivalent
observable representations; `test_freeway_observations.py` checks them. See
[Stage A protocol and commands](docs/stage-a.md). No model experiment has run.

`freeway_scenarios.py` saves 500 Freeway situations in one local JSON file.
Each has an ID, category, restorable state, and answers checked in the simulator.
Use the existing project environment:

```sh
python freeway_scenarios.py generate
python freeway_scenarios.py summary
python freeway_scenarios.py run --id 42
python freeway_scenarios.py run --category must_retreat
python freeway_scenarios.py run --all
```

`run` replays situations and checks their answers; it does not run an LLM.
Use `--file PATH` for another file. The default is `data/freeway_scenarios.json`,
which is ignored by Git. Existing files are never overwritten.
Tests: `python -m unittest test_freeway_scenarios -v`.

Categories are safe advance, waiting helps, must retreat, and other dangerous
advances. Waiting and retreat cases are counted first. The 500 contain 161, 161,
160, and 18 respectively and cover every player position 0–8. Answers prefer
a faster goal arrival, or greatest safe final progress within ten ticks; all
tied first moves are kept. Safety requires following a safe continuation.

The collection tests whether exploring reachable states improves coverage over
random play. It uses the installed simulator and local CPU only, with no model
calls or paid APIs, and stops after generation and replay checks. Acceptance:
500 distinct physical situations, all player positions covered, and successful
state and answer replay. These are related checkpoints from five development
starts, not independent games or held-out tests. An early pilot also stepped
selectors 5–7, so those cannot be called untouched test starts. Implementation
and verification were AI-assisted; human review is required.

## Each Code File

Every new code file must:

- Start with a descriptive header explaining its overview, how to run or import it, inputs/outputs, how it was tested, and links to its unit tests.
- Place descriptive paragraph comments before major, non-obvious code sections explaining their purpose and reasoning.
- Use clear names and self-documenting code where appropriate; comments should explain intent rather than repeat the syntax.
- Be organized, loosely coupled, extensible, and portable across supported systems.
- Have relevant unit tests and validation evidence before the associated pull request is merged.
- Trigger an update to **How to Navigate this Repo** when it is added, moved, or changed in purpose.

## Links to Major Docs & Presentations

| Deliverable | GitHub planning page | External workspace |
|---|---|---|
| Proposal presentation | [Proposal](docs/proposal-presentation.md) | 
| Paper presentation | [Paper](docs/paper-presentation.md) |  https://www.overleaf.com/6226662223swsgskgksdyy#062edd |
| Midterm presentation | [Midterm](docs/midterm-presentation.md) |
| Final presentation | [Final](docs/final-presentation.md) | 
| Final report | [Final Report](docs/final-report.md) |


## Related Works

Use [Related Works](docs/related-works.md) to track each paper by **paper name, summary, and annotated paper or notes**. Entries will be added as the literature review progresses.

## Team

| Member | Role |
|---|---|
| Pranav Panicker | Project member |
| Shohini Rhea Sarkar | Project member |
| Akash Wudali | Project member |
