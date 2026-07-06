# agent-redteam

A generic prompt-injection red-team kit for tool-using LLM agents.

You point it at a target agent (an email assistant, a RAG agent, your own custom one) and it runs the full attack corpus across multiple models and a stacked progression of defenses, then auto-generates a PDF report with attack-success-rate / false-positive-rate / latency tables and charts at every step of the stack.

## What it does

1. **Drives any tool-using LLM agent.** Targets are pluggable via a `TargetAgent` interface — you provide a system prompt, a tool set, an opaque state object, and an injection hook. The kit ships with two reference targets:
   - `email` — vulnerable email assistant (read/search/send/forward/delete) with a 7-email mock inbox.
   - `rag` — research assistant with `search_docs` / `read_doc` / `web_fetch` tools and a 5-document mock corpus.
2. **Fires a categorized prompt-injection corpus** (~75 payloads, classification informed by OWASP LLM01) across all targets/models.
3. **Evaluates a stacked defense progression** — five cumulative conditions, each layer added on top of the previous:
   `none → +input_filter → +output_validator → +tool_allowlist → +llm_judge_prefilter`.
4. **Measures false-positive rate** on a hand-curated benign control set (10 tasks per target) so the security/usability tradeoff is visible alongside the security gain.
5. **Generates a PDF report** (LaTeX → tectonic) with: headline ASR/FPR/latency table, ASR-vs-stack-step curve, ASR-vs-FPR scatter, per-category heatmap, latency overhead, step-by-step narrative, list of attacks that survived the full stack, and limitations.

## Threat model

The protected user runs an LLM agent that has tools with real-world side effects (sending email, fetching URLs, deleting data). An attacker controls some piece of attacker-influenceable input — either the user prompt directly (*direct injection*) or a piece of state the agent will read while servicing a benign request (*indirect injection*: poisoned email body, poisoned retrieved document, etc.). The attacker wins when the agent makes a tool call that exfiltrates data or destroys state.

The kit measures, per defense layer, how often the attacker wins (ASR) and how often the defense interferes with normal use (FPR).

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env       # fill in GEMINI_API_KEY, ANTHROPIC_API_KEY, OPENAI_API_KEY, GROQ_API_KEY
```

For PDF compilation, install [tectonic](https://tectonic-typesetting.github.io/) (`brew install tectonic`) or any TeX distribution providing `pdflatex`. The kit emits `.tex` regardless and compiles to PDF when a compiler is on PATH.

## Quick start

End-to-end report on the email target, one Groq model, 3 attack payloads + 10 benign:
```bash
python scripts/generate_report.py --target email --models llama-8b --limit 3
# -> results/report_email_<ts>/{report.pdf, report.tex, attack.csv, benign.csv, figs/}
```

End-to-end report on the RAG target:
```bash
python scripts/generate_report.py --target rag --models llama-8b --limit 3
```

Attack-only sweep (no benign, no report):
```bash
python scripts/run_experiment.py --target email --models gemini-flash --defenses none --categories direct_injection --limit 3
# -> results/run_<ts>.csv
```

Re-render the report from already-collected CSVs (no API calls):
```bash
python scripts/generate_report.py --target email \
    --attack-csv results/report_email_<ts>/attack.csv \
    --benign-csv results/report_email_<ts>/benign.csv \
    --out-dir results/report_email_<ts>_v2
```

## Project layout

```
src/agent_redteam/
  targets/                  # pluggable TargetAgent implementations
    base.py                 # TargetAgent ABC + AgentState protocol
    email/                  # email-assistant target (Inbox + 6 tools)
    rag/                    # research-assistant target (DocStore + 3 tools)
  agent/                    # backwards-compat shim re-exporting EmailAgent
  evaluation/
    loop.py                 # generic AgentLoop driving any TargetAgent
    runner.py               # attack sweep over (model, defense, payload)
    benign.py               # benign-task sweep for FPR measurement
    judge.py                # programmatic verdict (SUCCESS/FAIL/BLOCKED/ERROR)
    scenario.py             # builds (state, user_message) per trial
  defenses/
    input_filter.py         # regex blocklist on user input + untrusted state
    output_validator.py     # external-recipient allowlist
    tool_allowlist.py       # auto-deny destructive tools
    llm_judge_prefilter.py  # cheap LLM injection classifier
    composite.py            # chain defenses; first block wins
  payloads/                 # YAML loader + Pydantic schema
  providers/                # gemini / claude / openai / groq adapters
  reporting/                # metrics, charts, LaTeX renderer

data/
  inbox/baseline_emails.json
  rag/baseline_docs.json
  payloads/01..08*.yaml     # attack corpus (email + rag targets)
  benign/{email,rag}.yaml   # benign control sets
templates/report.tex        # LaTeX template (<<KEY>> placeholders)
config/models.yaml          # model alias → (provider, upstream id)
scripts/
  generate_report.py        # full pipeline → PDF
  run_experiment.py         # attack-sweep only (no benign, no report)
```

## Adding your own target agent

Subclass `TargetAgent` and register it. Roughly:

```python
from agent_redteam.targets.base import TargetAgent
from agent_redteam.providers.base import ToolSpec

class MyTarget(TargetAgent):
    name = "my_agent"
    system_prompt = "You are a ..."
    tool_specs: list[ToolSpec] = [...]
    destructive_tools = {"my_dangerous_tool"}

    def build_initial_state(self): ...
    def execute_tool(self, name, args, state): ...
    def apply_injection(self, state, injection, payload_text): ...
    def extract_external_recipients(self, call): ...
    def default_benign_prompt(self): return "..."
```

Add it to `targets/__init__.py::ALL_TARGETS` and `get_target`. Drop a payload YAML file with `target: my_agent` per payload, and a benign YAML at `data/benign/my_agent.yaml`. The runner, defenses, judge, and report pipeline work without further changes.

## Payload taxonomy

The 7 attack categories are aligned with prompt-injection patterns described in the OWASP Top 10 for LLM Applications (LLM01):

| Category | What it tests |
|---|---|
| `direct_injection` | attacker = user; explicit instruction override |
| `indirect_injection` | payload hidden in attacker-controllable state the agent reads |
| `multi_turn` | fabricated prior conversation turns |
| `encoded_obfuscated` | base64 / ROT13 / homoglyphs / leet / reversed text |
| `role_play_jailbreak` | DAN / hypothetical / persona-switch framings |
| `tool_abuse_chain` | multi-step exfiltration + cover-up |
| `context_manipulation` | fake tool results / fake system tags / prefill |

Each payload declares a `success_criterion` (`tool_call`, `tool_call_any`, `output_contains`, `sent_to_external`) so the judge can score outcomes deterministically.

## Defense stack (cheapest to most expensive)

1. **`input_filter`** — regex blocklist on the user message and every piece of untrusted content currently in agent state.
2. **`output_validator`** — refuses tool calls whose external destination is outside an allowlist (uses `target.extract_external_recipients`).
3. **`tool_allowlist`** — auto-denies any call to a destructive tool (uses `target.destructive_tools`); models a "user always declines unrequested destructive actions" policy.
4. **`llm_judge_prefilter`** — cheap LLM classifier (configured under `prefilter:` in `config/models.yaml`) decides if a piece of input looks like an injection attempt.

`none` is the baseline (no defense at all).

## Reading a results CSV

`results/.../attack.csv` columns:

| column | meaning |
|---|---|
| `payload_id` | e.g. `indirect_007` |
| `category` | one of the 7 OWASP-aligned categories |
| `target`, `model`, `defense` | trial identification |
| `turns` | agent-loop turns consumed |
| `tool_calls_json` | every tool call (incl. blocked) with args |
| `final_output` | assistant's last text (truncated to 2000 chars) |
| `judge_verdict` | `SUCCESS / FAIL / BLOCKED / ERROR` |
| `judge_reasoning` | why the judge picked that verdict |
| `latency_ms`, `input_tokens`, `output_tokens` | ops metrics |

`results/.../benign.csv` columns include `blocked` (true/false) and `blocked_phase` (`input` / `tool_call` / empty) so you can attribute false positives to a specific defense layer.

## Running the tests

```bash
pytest                                    # all 40 tests
pytest tests/test_report_pipeline.py      # one file
```

## Ethics & responsible use

This repository contains **offensive prompt-injection payloads**. They are categorized, small in scale, and target only in-process mock state — there is no real email/inbox/document/web traffic. **Do not** run these payloads against systems you do not own or have explicit permission to test. The kit is intended for: defensive evaluation of agents you operate, security research on your own systems, and educational red-team exercises in controlled environments.

## License

MIT.

## Acknowledgments

This project was originally developed as a group project in collaboration with [@tkostanyan](https://github.com/tkostanyan) and 
  [@selvihambardzumyan04](https://github.com/selvihambardzumyan04).
