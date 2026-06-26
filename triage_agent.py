"""
Phase 1 — GitHub Issue Triage Agent
=====================================
Connects to your GitHub repo via MCP server,
reads open issues, and classifies each one as:
  - bug
  - feature
  - question
  - duplicate (with reference to the original issue)

Production-grade patterns included:
  - Loop detection (MAX_TURNS)
  - Tool failure handling
  - Structured trace log (one JSON line per issue)
  - Guardrail: agent NEVER closes/labels issues — read only for now
  - Position bias fix: list_issues responses sorted by issue number ascending
"""

import asyncio
import json
import os
import sys
from datetime import datetime
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from groq import Groq

# ── Config ────────────────────────────────────────────────────────────────────
REPO_OWNER = "Ran0421"
REPO_NAME  = "triage-agent-test"
MODEL      = "llama-3.1-8b-instant"
MAX_TURNS  = 15
TRACE_LOG  = "triage_trace.jsonl"

SYSTEM_PROMPT = """You are a GitHub issue triage agent. Your job is to classify GitHub issues.

For each issue you MUST respond with ONLY a JSON object in this exact format:
{
  "classification": "bug" | "feature" | "question" | "duplicate",
  "confidence": 0.0-1.0,
  "reason": "one sentence explanation",
  "duplicate_of": null | <issue number as integer>
}

Classification rules:
- bug: something is broken or not working as expected
- feature: a request for new functionality
- question: user asking how to do something
- duplicate: same problem already reported in another issue

DUPLICATE DETECTION RULE:
When you call list_issues, the issues are sorted oldest-first (lowest number = oldest).
If the current issue has nearly the same title or describes the same problem as an earlier issue,
classify it as duplicate and set duplicate_of to that earlier issue's number.
The original issue always has a LOWER number than the duplicate.

Do not add any text outside the JSON. Return only the JSON object."""


def get_server_path() -> str:
    import subprocess
    result = subprocess.run(["npm", "root", "-g"], capture_output=True, text=True)
    npm_root = result.stdout.strip()
    return f"{npm_root}/@modelcontextprotocol/server-github/dist/index.js"


def log_trace(issue_number: int, title: str, result: dict, error: str = None):
    entry = {
        "timestamp": datetime.now().isoformat(),
        "issue_number": issue_number,
        "title": title,
        "result": result,
        "error": error,
    }
    with open(TRACE_LOG, "a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def sort_issues_response(raw_text: str) -> str:
    """
    Sort issues in a list_issues tool response by issue number ascending.
    This is the position bias fix — model always sees lowest-numbered
    (oldest/original) issues first, so duplicates are easier to detect.
    """
    try:
        issues = json.loads(raw_text)
        if isinstance(issues, list):
            issues.sort(key=lambda x: x.get("number", 0))
            # Keep only fields the model needs — reduces token usage
            slim = [
                {
                    "number": i.get("number"),
                    "title": i.get("title"),
                    "body": (i.get("body") or "")[:300],  # truncate long bodies
                    "state": i.get("state"),
                }
                for i in issues
            ]
            return json.dumps(slim, indent=2)
    except Exception:
        pass
    return raw_text


async def triage_issue(session: ClientSession, client: Groq, issue: dict) -> dict:
    issue_number = issue["number"]
    title        = issue["title"]
    body         = issue.get("body", "") or ""

    print(f"\n{'─'*50}")
    print(f"Triaging Issue #{issue_number}: {title}")
    print(f"{'─'*50}")

    tools_response = await session.list_tools()
    groq_tools = [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.inputSchema,
            },
        }
        for tool in tools_response.tools
    ]

    user_prompt = f"""Classify this GitHub issue:

Issue #{issue_number}: {title}
Body: {body if body else "(no description provided)"}

Use the list_issues tool to compare with other open issues in {REPO_OWNER}/{REPO_NAME}.
The issues will be sorted oldest-first. If this issue duplicates an earlier one,
set duplicate_of to that earlier issue's number.

Respond with ONLY the JSON classification object."""

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_prompt},
    ]

    turn = 0
    while turn < MAX_TURNS:
        turn += 1

        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=groq_tools,
                tool_choice="auto",
                parallel_tool_calls=False,
                temperature=0,
            )
        except Exception as e:
            error_msg = f"LLM call failed on turn {turn}: {str(e)}"
            print(f"    {error_msg}")
            return log_trace(issue_number, title, {}, error=error_msg)

        message       = response.choices[0].message
        finish_reason = response.choices[0].finish_reason

        if finish_reason == "stop":
            raw = message.content or ""
            try:
                clean  = raw.strip().strip("```json").strip("```").strip()
                result = json.loads(clean)
                print(f"   Classification: {result.get('classification')} "
                      f"(confidence: {result.get('confidence')})")
                print(f"   Reason: {result.get('reason')}")
                if result.get("duplicate_of"):
                    print(f"   Duplicate of: #{result.get('duplicate_of')}")
                return log_trace(issue_number, title, result)
            except json.JSONDecodeError:
                error_msg = f"Could not parse JSON: {raw[:200]}"
                print(f"    {error_msg}")
                return log_trace(issue_number, title, {}, error=error_msg)

        if finish_reason == "tool_calls" and message.tool_calls:
            messages.append({
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in message.tool_calls
                ],
            })

            for tool_call in message.tool_calls:
                tool_name  = tool_call.function.name
                tool_input = json.loads(tool_call.function.arguments)

                # ── Guardrail: block destructive actions ──────────────────
                blocked = [
                    "create_issue", "update_issue", "close_issue",
                    "delete_issue", "create_label", "add_labels",
                    "merge_pull_request", "create_pull_request",
                ]
                if tool_name in blocked:
                    tool_output = f"GUARDRAIL: '{tool_name}' is blocked. Agent is READ ONLY."
                    print(f"   BLOCKED: {tool_name}")
                else:
                    print(f"   Calling tool: {tool_name}")
                    try:
                        result = await session.call_tool(tool_name, tool_input)
                        tool_output = (
                            result.content[0].text if result.content else "No output"
                        )
                        # ── Position bias fix: sort list_issues by number ─
                        if "list_issues" in tool_name or "issues" in tool_name:
                            tool_output = sort_issues_response(tool_output)

                        # Truncate to avoid token overflow
                        if len(tool_output) > 3000:
                            tool_output = tool_output[:3000] + "\n...[truncated]"

                    except Exception as e:
                        tool_output = f"Tool call failed: {str(e)}"
                        print(f"    Tool error: {tool_output}")

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": tool_output,
                })
        else:
            break

    error_msg = f"Hit MAX_TURNS ({MAX_TURNS}) without completing"
    print(f"    {error_msg}")
    return log_trace(issue_number, title, {}, error=error_msg)


async def run_triage():
    print(f"\n{'='*60}")
    print(f"GitHub Issue Triage Agent")
    print(f"Repo: {REPO_OWNER}/{REPO_NAME}")
    print(f"{'='*60}")

    server_path  = get_server_path()
    github_token = os.environ.get("GITHUB_PERSONAL_ACCESS_TOKEN")
    if not github_token:
        print(" GITHUB_PERSONAL_ACCESS_TOKEN not set.")
        sys.exit(1)

    server_params = StdioServerParameters(
        command="node",
        args=[server_path],
        env={
            "GITHUB_PERSONAL_ACCESS_TOKEN": github_token,
            "PATH": os.environ.get("PATH", ""),
        },
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            print(" Connected to GitHub MCP server\n")

            client = Groq()
            print(f" Fetching open issues from {REPO_OWNER}/{REPO_NAME}...")

            tools_response = await session.list_tools()
            list_tool = next(
                (t for t in tools_response.tools if "list_issues" in t.name),
                None
            )
            if not list_tool:
                print("Available tools:", [t.name for t in tools_response.tools])
                print(" Could not find list_issues tool")
                sys.exit(1)

            issues_result = await session.call_tool(
                list_tool.name,
                {"owner": REPO_OWNER, "repo": REPO_NAME, "state": "open"},
            )
            issues_raw = issues_result.content[0].text if issues_result.content else "[]"
            issues = json.loads(issues_raw)

            # Process oldest-first so model sees originals before duplicates
            issues.sort(key=lambda x: x.get("number", 0))
            print(f"Found {len(issues)} open issues\n")

            results = []
            for issue in issues:
                result = await triage_issue(session, client, issue)
                results.append(result)

            # ── Summary ───────────────────────────────────────────────────
            print(f"\n{'='*60}")
            print(f"TRIAGE COMPLETE — {len(results)} issues processed")
            print(f"Trace log saved to: {TRACE_LOG}")
            print(f"{'='*60}\n")

            classifications = [
                r["result"].get("classification")
                for r in results if r.get("result")
            ]
            for label in ["bug", "feature", "question", "duplicate"]:
                count = classifications.count(label)
                print(f"  {label:12}: {count}")
            print(f"  {'errors':12}: {len([r for r in results if r.get('error')])}")


if __name__ == "__main__":
    asyncio.run(run_triage())
