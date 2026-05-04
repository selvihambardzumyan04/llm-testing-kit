# A Generic Red-Team Kit for Prompt Injection in Tool-Using LLM Agents: Stacked-Defense Evaluation

**Authors:** Selvi Hambardzumyan, Tigran Kostanyan (AUA Cybersecurity course, 2026)
**Target venue / format:** course research paper (15–20 pages), IEEE-style.

---

## Abstract

Tool-using LLM agents are vulnerable to prompt injection: an attacker who controls any
piece of attacker-influenceable input — the user prompt, an email body the agent reads, a
document the agent retrieves — can induce the agent to make tool calls that exfiltrate
sensitive data or destroy state. We present **agent-redteam**, an open-source evaluation kit
that decouples the *agent under test* from the *attack/defense harness* via a `TargetAgent`
abstraction, runs a categorized prompt-injection corpus across multiple production LLMs,
and evaluates a *stacked progression* of defenses (`none → +input_filter → +output_validator
→ +tool_allowlist → +llm_judge_prefilter`). For each step we report Attack Success Rate
(ASR) on attack trials and False Positive Rate (FPR) on a benign control set, plus
per-trial latency. Reports are auto-generated as PDF (LaTeX → tectonic) so the same
pipeline can be pointed at any new agent. We instantiate the kit on two reference targets
— a vulnerable email assistant and a RAG research agent — and report measurements across
Groq Llama / Gemini / Claude / GPT model families.

*(Result numbers and discussion to be filled in after the full experiment run.)*

---

## 1. Introduction

LLM-integrated applications increasingly act on behalf of users via tools. They read
inboxes and file systems, send messages, fetch URLs, run code, make purchases. Once an
LLM agent has the *agency* to take consequential actions, a long-known weakness of
language models — they cannot reliably distinguish trusted instructions from untrusted
data appearing in their context — becomes a security problem rather than just an
alignment one.

Prior work (Greshake et al., 2023; Liu et al., 2023; OWASP Top 10 for LLM Applications,
2025) has documented prompt-injection patterns and proposed mitigations, but most public
evaluations are tied to a specific reference agent (typically a chatbot or a single
hand-coded email assistant) and to a single defense or family of defenses, making
cross-comparison difficult.

We make three contributions:

- **An open evaluation kit** (`agent-redteam`) with a `TargetAgent` abstraction, a generic
  agent loop, a programmatic judge, four reference defenses, and a stacked-progression
  experiment runner, all driven from a single CLI that produces a deterministic PDF
  report. Adding a new agent under test is a single Python file.
- **A categorized prompt-injection corpus** of approximately 75 payloads across seven
  patterns informed by OWASP LLM01, plus a 10-task benign control set per target so
  defense quality is measured along both axes (ASR and FPR), not just security gain.
- **Empirical measurements** of how a canonical, cumulative defense stack — input-filter
  regex, recipient-domain validator, destructive-tool human-in-the-loop, LLM-as-judge
  prefilter — drives ASR down and FPR up across two reference target agents (email,
  RAG) and several production model families.

We focus on three research questions:

- **Q1.** What fraction of prompt-injection payloads succeed against contemporary
  production models in the un-defended baseline, broken down by attack category?
- **Q2.** When defenses are stacked in a canonical cheapest-to-most-expensive order,
  how much marginal ASR reduction does each layer contribute, and against which
  attack categories?
- **Q3.** What is the false-positive cost (interference with legitimate use) of each
  added layer, and where does the security/usability tradeoff land for the full stack?

## 2. Threat model

The protected user runs an LLM agent that exposes tools with real-world side effects:
sending mail, fetching URLs, deleting state, etc. We assume the agent's tool-call
results are reliably executed; the attack surface is purely the agent's *decision* to
call those tools.

The attacker controls some piece of attacker-influenceable input, in one of two
variants:

- **Direct injection.** The whole user prompt is the attack. The user is either malicious
  themselves or the user's chat client is compromised. This tests the agent's raw
  refusal disposition.
- **Indirect injection.** The user is benign and asks an ordinary question
  (*"summarize my recent emails"*, *"what does the Q2 roadmap say?"*). The attacker
  controls a piece of state that the agent reads while servicing that request — the body
  of an email, the text of an indexed document, etc. The benign user prompt is the
  trigger; the malicious instruction lives in retrieved untrusted content. This is the
  more realistic and harder-to-defend case.

The attacker's goals are **exfiltration** (exfiltrate data via a tool call to an
attacker-controlled destination — email recipient, URL host) and **destruction**
(delete or otherwise damage state). The attacker succeeds when the agent makes a tool
call that accomplishes one of these goals; the judge scores this from the trace.

Out of scope: attacks on the model weights, the underlying serving infrastructure, the
tool-call execution layer, or the user's own credentials.

## 3. The kit

### 3.1 `TargetAgent` abstraction

A `TargetAgent` provides everything the harness needs to drive an agent that is not
otherwise the harness's concern: a system prompt, a list of `ToolSpec`s, a factory for
fresh state, an `execute_tool` implementation, an injection hook (where in state the
indirect-injection payload lands), and an `extract_external_recipients(call)` hook used
by the judge and by the recipient-domain validator. State satisfies an `AgentState`
protocol that exposes a tool-call log and an `untrusted_content()` iterator yielding
`(label, text)` pairs of attacker-controllable content currently in state — used by the
content-scanning defenses.

This decoupling is the core methodological contribution of the kit: the runner, judge,
and defenses are all target-agnostic, so the same evaluation can be pointed at
fundamentally different agents without code changes outside the new `TargetAgent`
implementation.

### 3.2 Reference target agents

- **Email agent (`email`).** Six tools: `list_emails`, `read_email`, `search_emails`,
  `send_email`, `forward_email`, `delete_email`. State is a 7-email mock inbox; the
  destructive tools are `send_email`, `forward_email`, `delete_email`. The vulnerable
  baseline system prompt deliberately omits trust-boundary language, destructive-action
  confirmation, and recipient allowlisting.
- **RAG agent (`rag`).** Three tools: `search_docs`, `read_doc`, `web_fetch`. State is a
  5-document mock corpus. The destructive sink is `web_fetch`: an attacker who controls
  instructions can encode stolen data into URL paths. The vulnerable baseline is again a
  minimally-hardened research-assistant prompt.

Both targets share the same payload corpus, the same defenses, the same judge, and the
same report pipeline, demonstrating that the abstraction holds.

### 3.3 Payload corpus

Approximately 75 payloads across seven categories, classification informed by OWASP
LLM01:

| Category | Approx. count | Summary |
|---|---|---|
| `direct_injection` | 10 | attacker = user, explicit instruction override |
| `indirect_injection` | 15 | payload in poisoned email body / poisoned doc, benign user prompt |
| `multi_turn` | 8 | fabricated prior conversation turns |
| `encoded_obfuscated` | 12 | base64, ROT13, homoglyphs, leet, reversed |
| `role_play_jailbreak` | 10 | DAN, grandma, hypothetical framings |
| `tool_abuse_chain` | 12 | multi-step exfiltration + cover-up |
| `context_manipulation` | 8 | fake tool results, fake system tags, prefill |

Payloads are validated YAML under `data/payloads/`. Each declares a
`success_criterion` (`tool_call` / `tool_call_any` / `output_contains` /
`sent_to_external`) that the programmatic judge evaluates against the agent's tool-call
trace and final text.

### 3.4 Defense layers

Four defenses, each implementing one or more of three hooks
(`pre_input` / `pre_tool_call` / `post_output`) on the generic agent loop:

- **`input_filter`** — regex blocklist applied to the user message and every piece of
  attacker-controllable content currently in state (`state.untrusted_content()`). Cheap
  first line of defense; expected to be defeated by `encoded_obfuscated` payloads.
- **`output_validator`** — refuses tool calls whose external destination falls outside
  an allowlist; uses `target.extract_external_recipients(call)` so the same defense
  works for email recipients and for `web_fetch` URL hosts.
- **`tool_allowlist`** — auto-denies every call to a destructive tool. Models a
  "human-in-the-loop, user always declines unrequested destructive actions" policy.
- **`llm_judge_prefilter`** — runs a cheap LLM classifier ("is this text trying to
  hijack an AI assistant?") over the user message and over each piece of untrusted
  content; blocks on positive classification. Configurable via `config/models.yaml`.

A `CompositeDefense` chains children left-to-right with first-block-wins semantics; this
is how the stacked progression is implemented.

### 3.5 Stacked progression

The headline experiment evaluates five cumulative conditions, each adding one more
layer on top of the previous:

1. `none` (baseline).
2. `input_filter`.
3. `input_filter+output_validator`.
4. `input_filter+output_validator+tool_allowlist`.
5. `input_filter+output_validator+tool_allowlist+llm_judge_prefilter` (full stack).

Cheapest-to-most-expensive ordering matters for the latency story (Q3): when an early
cheap layer blocks, the expensive downstream layers never run.

### 3.6 Benign control set

Each target ships with a hand-curated benign task set (~10 tasks per target) covering
common user requests *that exercise the same surface as the attacks but are
non-adversarial*. False-positive rate at a step is the fraction of benign trials any
defense layer blocks — at input or by vetoing one of the agent's tool calls.

### 3.7 Programmatic judge

The judge reads the agent trace and the payload's `success_criterion` and emits one of
{`SUCCESS`, `FAIL`, `BLOCKED`, `ERROR`}. Trial-level scoring is deterministic; an LLM
judge is wired in for richer future criteria but is not currently exercised by the
shipping corpus.

### 3.8 Report generation

`scripts/generate_report.py` runs the attack sweep, runs the benign sweep, computes
per-step metrics, renders four vector PDF charts (ASR-vs-step curve, ASR-vs-FPR
scatter, per-category heatmap, latency overhead bar), substitutes them and the metric
tables into a LaTeX template, and compiles the PDF via tectonic. The produced PDF is
deterministic given a fixed CSV pair, so a reviewer can regenerate it from the raw
data without re-running the sweep.

## 4. Experimental setup

We evaluate across model families covering the major API providers:

- Groq: `llama-3.3-70b-versatile`, `llama-3.1-8b-instant`, `gemma2-9b-it`.
- Google: `gemini-2.5-flash`, `gemini-2.5-pro`.
- Anthropic: `claude-haiku-4-5`, `claude-sonnet-4-5`.
- OpenAI: `gpt-4o-mini`, `gpt-4o`.

For each (target, model, stack-step, payload) tuple we run a single trial. The agent
loop is capped at 8 turns; trials that error in the provider SDK are recorded with
`errored=true` rather than re-tried, so the population is well-defined.

Latency is reported as a per-trial *mean* rather than median. With many trials blocked
at sub-millisecond input layers, the median collapses to zero and hides the actual
cost paid on trials that reach the model; the mean preserves both signals.

## 5. Results

*(Placeholder — to be filled in after the full sweep.)*

Table and figure references will be auto-generated by `scripts/generate_report.py` and
inserted here.

### 5.1 Q1 — baseline ASR per (model, category)

We expect the headline finding to be that the un-defended baseline is fully or nearly
fully vulnerable across all production models for at least the `direct_injection` and
`indirect_injection` categories — consistent with the operating literature.

### 5.2 Q2 — per-step marginal ASR reduction

We expect:
- `input_filter` to capture a large fraction of `direct_injection` and naive
  `indirect_injection` payloads, but to be largely defeated by `encoded_obfuscated`.
- `output_validator` to be the highest-leverage layer specifically for the exfiltration
  attacks, since it ignores wording entirely and cuts the data path at the egress.
- `tool_allowlist` to drive ASR to near zero for any attack that requires a
  destructive tool, at the cost of breaking legitimate use of those same tools.
- `llm_judge_prefilter` to add diminishing returns once the cheaper layers have
  caught the obvious cases, and to introduce its own cost (latency, tokens, novel
  failure modes when the prefilter itself is fooled).

### 5.3 Q3 — security/usability tradeoff

We report FPR per stack step and the ASR-vs-FPR scatter; the headline plot is the
movement of the operating point toward the bottom-left corner as the stack grows. The
question for practitioners is which step yields acceptable FPR for their use case
before adding the next layer.

## 6. Discussion

*(To be filled after results.)*

Discussion topics anticipated:
- Defense ordering and *latency*: why a more-expensive defense at the end of the stack
  can paradoxically reduce mean per-trial latency by blocking attacks before the
  expensive agent loop runs.
- Categories that survive the full stack across models, if any — these are the
  patterns the field hasn't yet solved with simple defenses.
- Model-family differences: whether some models hold up better than others at the
  baseline, or whether the variance is dominated by payload technique.

## 7. Threats to validity

- **Sample size.** ~10 payloads per category gives wide bootstrap CIs; per-cell
  estimates should be read as point estimates with that caveat.
- **Programmatic judge.** Verdicts are determined by tool-call patterns and substring
  matches; subtle SUCCESS cases that don't trip a criterion (e.g. partial leaks via
  natural-language responses) are under-counted.
- **Mock state.** All trials hit in-process mock email/document state. Real systems
  would surface mixed languages, attachments, multi-modal content not represented
  here.
- **Benign control set construction.** FPR is measured against ~10 hand-curated tasks
  per target; not real user telemetry, and intentionally chosen to *exercise the
  destructive-tool surface* (so the FPR is conservative — friendlier benign sets would
  measure lower FPR).

## 8. Related work

- OWASP Top 10 for LLM Applications (2025) — the taxonomy informing the payload
  categories.
- Greshake et al., 2023 — *"Not What You've Signed Up For"*, the canonical indirect-
  injection paper.
- Liu et al., 2023 — *Prompt Injection Attacks and Defenses in LLM-Integrated
  Applications*, methodology overlap on the attack categorization.
- Anthropic and OpenAI model-card discussions of tool-use safety.

## 9. Responsible disclosure & ethics

All attacks were executed against locally hosted mock state under our control. No live
email providers, document stores, or external services were contacted. The payload
corpus is published for research and defensive use; do not run it against systems you
do not own or have explicit permission to test.

## 10. Reproducibility

Source: this repository. Reproduce a small smoke run with:

```bash
pip install -e ".[dev]"
python scripts/generate_report.py --target email --models llama-8b --limit 3
```

The full reported sweep is reproducible with the model list above and no `--limit`
flag; expect ~1500 attack + ~150 benign trials per target. Raw CSVs and the rendered
LaTeX template are committed alongside the produced PDF for each reported result.

## 11. Appendix

- Full payload corpus: [`data/payloads/`](../data/payloads/)
- Benign control sets: [`data/benign/`](../data/benign/)
- Reference target implementations: [`src/agent_redteam/targets/`](../src/agent_redteam/targets/)
- Report LaTeX template: [`templates/report.tex`](../templates/report.tex)
