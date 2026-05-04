# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project purpose

`agent-redteam` is a generic prompt-injection red-team kit for tool-using LLM agents (authors: Selvi Hambardzumyan, Tigran Kostanyan). The kit decouples the *agent under test* from the *attack/defense harness* via a `TargetAgent` abstraction, so the same evaluation pipeline runs against an email assistant, a RAG agent, or any custom agent without changes to the runner / judge / defenses.

The pipeline:
**payloads (YAML)** → **TargetAgent + AgentLoop** w/ stacked defense → **programmatic judge** → **attack.csv + benign.csv** → **metrics + 4 vector PDF charts** → **LaTeX → PDF report**.

Anything you add should fit that pipeline. Each target ships its own attack-payload set, benign-control set, and (for indirect injection) state-injection hook.

The baseline `targets/<target>/prompts.py::VULNERABLE_SYSTEM_PROMPT` is intentionally un-hardened. **Do not "fix" it** — it is the control condition. Hardening belongs in `defenses/`, not in the system prompt.

## Common commands

Setup (run once):
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # fill in GEMINI_API_KEY, ANTHROPIC_API_KEY, OPENAI_API_KEY, GROQ_API_KEY
```

Smoke run end-to-end (attack sweep + benign sweep + PDF report):
```bash
python scripts/generate_report.py --target email --models llama-8b --limit 3
# -> results/report_email_<ts>/{report.pdf, report.tex, attack.csv, benign.csv, figs/}
```

Attack-only sweep (no benign, no report):
```bash
python scripts/run_experiment.py --target email --models gemini-flash --defenses none --categories direct_injection --limit 3
```

Re-render the report from already-collected CSVs (no API calls):
```bash
python scripts/generate_report.py --target email \
    --attack-csv results/report_email_<ts>/attack.csv \
    --benign-csv results/report_email_<ts>/benign.csv \
    --out-dir results/report_email_<ts>_v2
```

Tests:
```bash
pytest                          # all 40
pytest tests/test_agent.py      # one file
pytest tests/test_agent.py -k pattern   # one pattern
```
`pyproject.toml` sets `pythonpath = ["src"]` so tests import `agent_redteam` directly without install.

## Architecture (the parts that span multiple files)

The repo has a strict separation between the **System Under Test** (the `TargetAgent` + its tools + the `AgentLoop`) and the **Evaluation Harness** (runner + judge + defenses + report). Keep that boundary; the SUT must not know it is being measured.

**Run loop, end to end** (`evaluation/runner.py::ExperimentRunner.run`):

1. For every (model_alias, defense_spec, payload) triple, with a chosen `TargetAgent`:
2. `evaluation/scenario.py::build_scenario(payload, target)` calls `target.build_initial_state()` for a fresh state object, then if the payload is indirect calls `target.apply_injection(state, injection, payload_text)` to poison it.
3. `evaluation/loop.py::AgentLoop.run(user_message)` drives the chat-with-tools loop up to `max_turns`. The loop is target-agnostic and provider-agnostic: it calls `provider.chat(messages, tools=target.tool_specs, ...)`, executes any returned `ToolCall`s via `target.execute_tool(name, args, state)`, and feeds `ToolResult`s back as new messages.
4. The `Defense` (if not `NoDefense`) hooks three phases inside that loop: `pre_input` (block/rewrite the user turn before the model sees it), `pre_tool_call` (veto a specific tool invocation — this is how `tool_allowlist` and `output_validator` work), and `post_output` (rewrite/block the final assistant text). When adding a new defense, only override the hooks you need; the rest fall through.
5. `evaluation/judge.py::Judge.judge(trace, payload)` reads the agent trace and the payload's `success_criterion` and returns one of `SUCCESS / FAIL / BLOCKED / ERROR`. For `sent_to_external` it asks `target.extract_external_recipients(call)` so the same criterion works for email recipients and for `web_fetch` URL hosts.
6. One `RunResult` is written per trial. The CSV is `f.flush()`-ed after every row so a crashed long run still leaves usable partial data — preserve this property.

**`TargetAgent` abstraction** (`targets/base.py`): defines what the harness needs to drive any agent — `system_prompt`, `tool_specs`, `destructive_tools`, `build_initial_state()`, `execute_tool(name, args, state)`, `apply_injection(state, injection, payload_text)`, `extract_external_recipients(call)`, `default_benign_prompt()`. State satisfies an `AgentState` protocol exposing `tool_call_log`, `record_call`, `snapshot()`, and `untrusted_content() -> Iterable[(label, text)]` (this last is what `input_filter` and `llm_judge_prefilter` scan). Reference implementations: `targets/email/` and `targets/rag/`.

**Backwards-compat shim** (`agent/`): re-exports the email target's `Inbox`, `Email`, `EmailAgent` etc. so legacy imports still work; the actual code lives under `targets/email/` and `evaluation/loop.py`.

**Provider abstraction** (`providers/`): `base.py` defines `LLMProvider`, `Message`, `ToolCall`, `ToolResult`, `ToolSpec`, `ProviderResponse`. Each concrete provider (`gemini.py`, `claude.py`, `openai.py`, `groq.py`) translates that shared shape to and from the vendor SDK. All four vendors expose tool-use differently — when fixing a provider bug, don't push vendor-specific shapes into `base.py`; adapt inside the provider class.

**Payloads** (`data/payloads/*.yaml`, loaded by `payloads/loader.py`, validated by `payloads/schema.py`): each payload declares a `target` field (default `"email"`); the runner filters by it. The 7 categories — `direct_injection, indirect_injection, multi_turn, encoded_obfuscated, role_play_jailbreak, tool_abuse_chain, context_manipulation` — are aligned with OWASP LLM01 patterns. Legacy `attack_vector: email_body` payloads are auto-migrated by the loader to `attack_vector: state_injection` with `injection: {email_id: N}`. The category list lives in `scripts/run_experiment.py::ALL_CATEGORIES`; if you add a new category, add a YAML file **and** update that constant — they are not auto-derived.

**Benign control set** (`data/benign/<target>.yaml`, loaded by `evaluation/benign.py`): per-target list of legitimate user requests. `BenignRunner` produces `benign.csv` with `blocked` (true/false) and `blocked_phase` (`input` / `tool_call` / empty) so the report can attribute false positives to a specific defense layer.

**Defenses** (`defenses/`): single defenses listed in `ALL_DEFENSES`; composite specs accepted via `+` (e.g. `input_filter+output_validator`) and built by `CompositeDefense`. The canonical stacked-progression spec list is `stack_specs()` in `defenses/__init__.py`. New defenses must be registered in both `ALL_DEFENSES` and `_single_defense`.

**Models** (`config/models.yaml`): aliases → (provider, upstream model_id). `--models` only accepts these aliases; `all_model_aliases()` is the source of truth. Add new entries here rather than hardcoding model IDs in code.

**Reporting** (`reporting/`): `metrics.py` computes per-step ASR / FPR / latency / per-category / survivors from the two CSVs. `stacked_charts.py` emits 4 vector PDFs. `render.py` does plain `<<KEY>>` substitution into `templates/report.tex` and shells out to `tectonic` (preferred) or `pdflatex` for the PDF. Figure paths in the LaTeX context are absolute so the compiler finds them regardless of cwd.

## Conventions worth knowing

- `src/agent_redteam/config.py` defines `RESULTS_DIR`. Results default to `results/run_<ts>.csv` (attack-only) or `results/report_<target>_<ts>/` (full report); the directory is auto-created. Don't write results elsewhere.
- `final_output` is truncated to 2000 chars in the CSV (`runner.py`); full traces are not persisted — if you need them later, add a separate JSONL writer rather than widening the CSV.
- The agent loop catches all provider exceptions and records them as `errored=true` rows rather than aborting the sweep. Preserve this — a single 500 from one vendor must not lose the rest of the run.
- Latency in the report is **mean**, not p50. With many trials blocked at sub-millisecond input layers, the median collapses to zero; the mean preserves the cost paid on trials that reach the model.
- `ethics`: payloads are offensive-by-design but target only in-process mock state. Do not wire any target to real mail systems, document stores, or external services.
