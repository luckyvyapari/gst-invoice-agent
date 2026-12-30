# GST Invoice Extraction & Triage Agent

A working LLM system for one enterprise-finance job: read Indian GST invoices, decide **accept / needs review / reject**, explain why, and do it as cheaply as accuracy allows. It covers evaluation, model routing, self-hosted inference, tracing, document extraction and a tool-calling agent built from a declarative spec.

Everything runs locally on Ollama. The same code talks to vLLM in production through the OpenAI-compatible client.

---

## Architecture

```text
invoice text ──► FastAPI /extract ──► Model cascade ──────────────────────────────► decision + reason + trace_id
                                     │ tier 1: llama3.2 (3B)  ── JSON (constrained) ─┐
                                     │                                               ▼
                                     │                        Code validation (never the LLM):
                                     │                        GSTIN check digit · state code · grounding
                                     │                        (value must appear in the page) · arithmetic
                                     │                        · CGST = SGST · IGST xor CGST/SGST · GST slab
                                     │ rejected? ─► tier 2: phi4 (14B) + the errors as feedback
                                     │ both reject the same numbers ─► "document error" ; disagree ─► "unreliable"
                                     ▼
                     OpenTelemetry spans (gen_ai.* + rei.decision/errors/cost) ─► JSONL | console | OTLP

FastAPI /agents/run ──► Agent built from agents/invoice_triage.json
                        model + instructions + tool allowlist + step budget
                        tools: extract_invoice · verify_gstin · check_gst_rate · approve_invoice · route_to_review
                        guardrail: approve_invoice only works if code accepted the invoice
                        safety net: any document the agent did not decide goes to human review
```

---

## What is where

| Capability | Implementation | File |
|---|---|---|
| Python services with tests, typing, packaging | Package `rei_agent`, 47 tests, ruff, mypy clean, hatchling build, CI | `pyproject.toml`, `tests/`, `.github/workflows/ci.yml` |
| LLM application | Real extraction via Ollama structured outputs | `src/rei_agent/extract.py`, `llm.py` |
| Agent design (tool calling) | Tool loop with allowlist, step budget, guardrail, safety net | `src/rei_agent/agent.py` |
| Evaluation with test sets | 60-case golden set, decision + field accuracy, false-accept rate, cost, p95, release gate | `src/rei_agent/evaluate.py`, `data/golden.jsonl` |
| Model routing by cost / accuracy | Cascade: cheap model first, escalate with validation errors | `extract.py` |
| Self-hosted inference | Ollama client (dev) + OpenAI-compatible client for `vllm serve` | `llm.py` |
| Prompt-to-agent builder | Agent = JSON spec; runtime enforces it | `agents/invoice_triage.json`, `agent.py` |
| Document extraction (Indian invoices) | GSTIN check digit, lakh amounts, CGST/SGST/IGST rules, Hindi labels | `gstin.py`, `schema.py`, `datagen.py` |
| Tracing (OpenTelemetry) | OTel spans with GenAI conventions | `tracing.py` |

---

## Results

60-invoice golden set (45 valid, 15 wrong on purpose), Apple M4 Pro, Ollama, 2026-12-13. Full reports: [`reports/`](./reports).

| Mode | Decision accuracy | False accept | False reject | Field accuracy | Escalated | Cost / 1k docs* | p50 | p95 | Gate (≥0.90, 0 FA) |
|---|---|---|---|---|---|---|---|---|---|
| Regex baseline | 0.700 | **0.15** | 0.375 | 0.859 | — | $0 | 0 ms | 0 ms | ❌ |
| llama3.2 (3B) only | 0.900 | 0.00 | 0.150 | 0.959 | — | $0.0115 | 2.4 s | 2.6 s | ✅ |
| phi4 (14B) only | **0.983** | 0.00 | 0.025 | 0.997 | — | $0.0568 | 5.5 s | 6.1 s | ✅ |
| **Cascade** 3B → 14B | **1.000** | 0.00 | **0.000** | **1.000** | 43% | **$0.0383** | **2.8 s** | 9.1 s | ✅ |

\* Assumed hosted-equivalent prices; see "Cost model" below.

**Reading the table:** the cascade gets **every invoice right**, better than the big model alone, at **67% of its cost** and **half its median latency**. The 57% of invoices the 3B model handles never touch the 14B model. Most important: **no wrong invoice was accepted** by any LLM mode, because the decision is made in code.

**How the numbers got here (each found by the eval or the traces, fixed in code):**

| Run | Finding | Fix | Effect |
|---|---|---|---|
| 1 | phi4 returned only 3 of 9 keys on buyer-first and Hindi invoices | Every key required (nullable) in the output schema | phi4 0.783 → 0.983 |
| 1 | 10% false accepts: the model copied the label `"l nvoice  No :"` or invented a number | Grounding (ID must be in the page) + ID format check | false accepts 0.10 → 0.05 |
| 2 | Last false accept: llama3.2 put the date `17/01/2026` in invoice_number (found in `traces/spans.jsonl`) | Reject a date-shaped invoice number | false accepts 0.05 → **0.00** |
| 3 | Cascade anchoring: phi4 read lakh amounts (`13,50,006.45`) correctly alone, but copied the 3B model's misread `13500064.45` because the feedback quoted it | Feedback names *what* failed, never the failed values (`FEEDBACK_HINTS` in `extract.py`) | cascade 0.967 → **1.000** |

**Lesson from run 3:** escalation feedback must not contain the wrong answer. A stronger model anchors on numbers it is shown, even when it could read the page correctly on its own.

---

## Run

```bash
uv sync --extra dev
uv run pytest -q                                   # 47 tests, scripted LLM, no Ollama needed
uv run python -m rei_agent.evaluate --mode regex   # baseline, instant

ollama pull llama3.2 && ollama pull phi4
uv run python -m rei_agent.evaluate --mode cascade # release gate; writes reports/eval-cascade.{json,md}
uv run pytest -m live -s                           # end-to-end agent against Ollama

uv run uvicorn rei_agent.api:app --reload
curl -s localhost:8000/extract -H 'content-type: application/json' \
  -d '{"document_text":"GSTIN: 27AAPFU0939F1ZV\nInvoice No: INV-1\nDate: 2026-03-12\nSubtotal: 10000\nCGST: 900\nSGST: 900\nTotal: 11800"}'
```

| Setting | Default | Meaning |
|---|---|---|
| `REI_SMALL_MODEL` / `REI_LARGE_MODEL` | `llama3.2` / `phi4` | Cascade tiers |
| `REI_LLM_BACKEND` | `ollama` | `openai` = any `/v1/chat/completions` server (vLLM), with `OPENAI_BASE_URL` |
| `REI_TRACE_EXPORTER` | `jsonl` | `jsonl` (traces/spans.jsonl), `console`, `otlp` (`--extra otlp`), `none` |

**Cost model.** Self-hosted tokens have no per-token price, so the cost column uses assumed hosted-equivalent prices (small $0.02/$0.04, large $0.10/$0.20 per million input/output tokens) to make the routing trade-off visible. Change them in `extract.default_tiers()`.

---

## Design decisions

| Decision | Why |
|---|---|
| The LLM only reads; code decides | Models invent and mis-add. Check digit, arithmetic, tax split and grounding are exact in code and cost nothing. |
| Every key **required** (nullable) in the output schema | With optional keys, constrained decoding let phi4 return 3 of 9 keys on buyer-first invoices. |
| Grounding check: IDs must appear in the page | The first eval run had 10% false accepts: on invoices with no number, the model copied the label (`"l nvoice  No :"`) or invented one. |
| Escalate with the errors as feedback | The large model sees *what* failed, not just the same prompt again. |
| "Document error" vs "unreliable reading" | If two models read the same numbers and they still fail, the invoice itself is wrong. That's a different message for the AP clerk. |
| Synthetic golden set, seeded | Real invoices are private. The generator covers the failure modes (lakh grouping, buyer-first layout, Hindi labels, OCR noise, round-off, mixed rates, wrong-on-purpose documents), and CI checks it is reproducible. |
| No agent framework | ~150 lines of loop, so the mechanics (allowlist, budget, guardrail) are visible. |

---

## Limits

- The invoices are generated test data. Company names, GSTINs and amounts do not come from real invoices, so accuracy on real scanned invoices is not measured.
- Input is text. OCR is not part of this repo.
- Results were measured on Ollama. The vLLM path uses the same OpenAI-compatible client but was not benchmarked.
