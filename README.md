# GitHub Issue Triage Agent

An MCP-based agentic system that automatically triages GitHub issues — classifying them as bugs, features, questions, or duplicates — with full guardrails, observability, and a ground-truth eval harness.

Built as a placement portfolio project targeting AI/ML Engineer roles.

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    triage_agent.py                       │
│                                                          │
│   ┌─────────────┐         ┌──────────────────────────┐  │
│   │  Groq API   │         │   GitHub MCP Server      │  │
│   │  (Llama     │◄───────►│   @modelcontextprotocol/ │  │
│   │   3.1 8B)   │  broker │   server-github          │  │
│   └─────────────┘         └──────────────────────────┘  │
│          ▲                           ▲                   │
│          │ tool calls                │ GitHub REST API   │
│          ▼                           ▼                   │
│   ┌─────────────────────────────────────────────────┐   │
│   │              Agentic Loop                        │   │
│   │  1. Fetch open issues (sorted oldest-first)     │   │
│   │  2. For each issue: classify via LLM             │   │
│   │  3. Check for duplicates via list_issues tool    │   │
│   │  4. Write structured result to trace log         │   │
│   └─────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
                          │
                          ▼
                  triage_trace.jsonl
                  (one JSON line per issue)
                          │
                          ▼
                       eval.py
                  (precision / recall report)
```

---

## Key Engineering Decisions

### 1. MCP over direct GitHub API calls
Using the Model Context Protocol means the agent is not tied to GitHub. Swapping in a Jira or Linear MCP server requires zero changes to the agent code — only the server changes. This separation of concerns is the core architectural bet.

### 2. Position bias fix at the data layer
**Problem found:** On the first run, issue #5 ("App crashes when uploading PDF files") was misclassified as a bug with `duplicate_of: 7` instead of `duplicate_of: 1`. Root cause: GitHub API returns issues newest-first, so the model saw #7 before #1 and latched onto the wrong match.

**Fix:** The `sort_issues_response()` function intercepts the `list_issues` tool response and sorts by issue number ascending before the model ever sees it. The original issue always has the lowest number, so the model structurally cannot see a duplicate before its original.

**Decision:** Fixed at the data layer, not the prompt layer. Prompt instructions to "pick the lowest number" were ignored by the model — sorting the data is deterministic and reliable.

### 3. Read-only guardrails
The agent can never close, label, merge, or modify issues. A blocklist of destructive tool names is checked before every tool call. Any attempt triggers a `GUARDRAIL` message fed back to the model explaining it is read-only.

This matters in production: an agent that can write has blast radius. Phase 1 deliberately limits the agent to read-only to establish trust before expanding permissions.

### 4. Structured output with JSON enforcement
The model is instructed to respond only in a fixed JSON schema:
```json
{
  "classification": "bug | feature | question | duplicate",
  "confidence": 0.0-1.0,
  "reason": "one sentence",
  "duplicate_of": null | <issue number>
}
```
Free-text responses are rejected at parse time and logged as errors. This makes downstream processing reliable and the trace log machine-readable.

### 5. Token overflow protection
`list_issues` can return hundreds of issues with long bodies. Tool responses are truncated at 3000 characters and issue bodies at 300 characters before being fed to the model. Prevents context window overflow without losing the information needed for classification.

---

## Results

Evaluated against 7 manually labelled issues:

| Metric | Score |
|---|---|
| Overall accuracy | 7/7 = 100% |
| Duplicate detection | 1/1 = 100% |
| Bug precision/recall | 100% / 100% |
| Feature precision/recall | 100% / 100% |
| Question precision/recall | 100% / 100% |

---

## Failure Mode Discovered

**Issue #5 misclassified on first run:**
- Predicted: `bug`, `duplicate_of: 7`
- Expected: `duplicate`, `duplicate_of: 1`
- Root cause: position bias — model saw #7 first in the API response
- Fix: sort tool response by issue number ascending in `sort_issues_response()`
- Result after fix: 7/7 correct

This is documented here because finding and fixing a real LLM failure mode is more valuable than a project that worked first try.

---

## Production Patterns Demonstrated

| Pattern | Where |
|---|---|
| MCP Host/Client/Server separation | Full architecture |
| Agentic loop with MAX_TURNS detection | `triage_agent.py` line 113 |
| Tool failure handling | `triage_agent.py` line 157 |
| Read-only guardrails | `triage_agent.py` line 140 |
| Position bias mitigation | `sort_issues_response()` function |
| Structured trace logging | `triage_trace.jsonl` |
| Ground truth eval harness | `eval.py` |
| Token overflow protection | Tool response truncation at 3000 chars |

---

## Setup

```bash
# 1. Install dependencies
pip install "mcp[cli]" groq

# 2. Install GitHub MCP server
npm install -g @modelcontextprotocol/server-github

# 3. Set API keys
export GROQ_API_KEY=your_groq_key
export GITHUB_PERSONAL_ACCESS_TOKEN=your_github_token

# 4. Run the agent
cd triage-agent
python3 triage_agent.py

# 5. Run eval
python3 eval.py
```

---

## Stack

- **LLM:** Llama 3.1 8B via Groq (free tier, `temperature=0` for determinism)
- **Agent protocol:** Model Context Protocol (MCP)
- **GitHub integration:** `@modelcontextprotocol/server-github`
- **Eval:** Custom ground truth harness with precision/recall
- **Trace format:** JSONL (one decision per line, machine-readable)

---

## Interview Q&A

**Q: Why MCP instead of LangChain tools?**
MCP is a protocol, not a library. Any MCP-compatible client can use any MCP server without custom integration code. LangChain tools are tightly coupled to LangChain's runtime.

**Q: Why Llama 3.1 8B instead of a larger model?**
Larger Groq models (70B) produced malformed tool call syntax during development. The 8B model with `temperature=0` and `parallel_tool_calls=False` produces reliable structured output. Model size is not the right optimization target — output reliability is.

**Q: What would break at 10x the issue volume?**
Two things: the `list_issues` call fetches all issues every time (no pagination or caching), and each issue makes a separate LLM call (no batching). At scale you'd want a vector index over closed issues for duplicate detection rather than fetching the full list each time.

**Q: How would you extend this to actually label issues on GitHub?**
Remove the blocked tools from the guardrail list and add a human-approval step: agent proposes a label, writes it to a pending queue, a human approves, then a separate writer agent applies it. This keeps the blast radius controlled.
