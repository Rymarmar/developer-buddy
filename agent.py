"""Bounded agent loop for Inspector Bugsby. The APP runs the tools; the LLM only chooses actions."""
import json
import re
import time
from datetime import datetime
from pathlib import Path

from tools import CASES, TOOL_DESCRIPTIONS, inspect_case, run_checks

ROOT = Path(__file__).resolve().parent
MAX_TOOL_RUNS = 4
MAX_MODEL_CALLS = 5
TOOLS = {"inspect_case": inspect_case, "run_checks": run_checks}
DEFAULT_TASK = "Investigate this program and explain the most important result to a beginner."


class ModelUnavailable(Exception):
    """Raised when the model service cannot be used (quota, network, bad key...)."""


def load_prompt():
    return (ROOT / "system_prompt.txt").read_text(encoding="utf-8")


def gemini_caller(api_key, model):
    """Return call(transcript)->str using the Gemini Developer API."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=30000))
    config = types.GenerateContentConfig(
        system_instruction=load_prompt(),
        response_mime_type="application/json",
        temperature=0.2,
    )

    def call(transcript):
        msg, etype = "", "Error"
        for attempt in range(3):  # retry only temporary 503 "high demand" errors (2 retries)
            try:
                return client.models.generate_content(
                    model=model, contents=transcript, config=config
                ).text or ""
            except Exception as e:  # SDK raises many error types
                msg, etype = str(e), type(e).__name__
                if ("503" in msg or "UNAVAILABLE" in msg) and attempt < 2:
                    time.sleep(3 * (attempt + 1))
                    continue
                break
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
            raise ModelUnavailable("The free model quota/rate limit is used up right now. Please try again in a minute.")
        if "API key" in msg or "401" in msg or "403" in msg or "PERMISSION" in msg:
            raise ModelUnavailable("The model credential is missing or was rejected.")
        raise ModelUnavailable(f"The model service did not respond ({etype}: {msg[:300]}).")

    return call


def parse_action(raw):
    text = raw.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        raise ValueError("not valid JSON")
    if not isinstance(obj, dict) or obj.get("action") not in (*TOOLS, "final"):
        raise ValueError("'action' must be inspect_case, run_checks or final")
    return obj


def _status(checks):
    """Controller-side status label, computed from the REAL tool result (never from the model)."""
    if checks["status"] == "timeout":
        return "did not run (timeout)"
    code = checks.get("exit_code")
    if code == 0:
        return "passed"
    if code == 1:
        return "failed (some tests did not pass)"
    return f"did not run properly (pytest exit code {code}) - not a confirmed bug"


def _excerpt(checks):
    return "\n".join(checks.get("output", "").strip().splitlines()[-14:])


def _result(case_id, task, model, trace, model_calls, tool_runs, report=None, error=None, checks=None):
    return {
        "case_id": case_id, "task": task, "model": model, "mode": "live",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "trace": trace, "model_calls": model_calls, "tool_runs": tool_runs,
        "report": report, "error": error,
        "observed_status": _status(checks) if checks else None,
        "excerpt": _excerpt(checks) if checks else None,
    }


def run_agent(case_id, task, call_model, model_name=""):
    if case_id not in CASES:
        return _result(case_id, task, model_name, [], 0, 0,
                       error="Unsupported case. Choose calculator, task_counter or average.")
    trace, seen = [], {}
    model_calls = tool_runs = 0
    transcript = (
        f"TASK: {task}\nSELECTED CASE ID: {case_id}\n"
        f"TOOLS: {json.dumps(TOOL_DESCRIPTIONS)}\nLimits: {MAX_TOOL_RUNS} tool runs, {MAX_MODEL_CALLS} model calls.\n"
        "Reply with one JSON action."
    )

    def note(extra):
        nonlocal transcript
        transcript += "\n\n" + extra

    while model_calls < MAX_MODEL_CALLS:
        if model_calls == MAX_MODEL_CALLS - 1:
            note("[Controller] Last model call: you must give the final report now.")
        try:
            raw = call_model(transcript)
        except ModelUnavailable as e:
            return _result(case_id, task, model_name, trace, model_calls, tool_runs,
                           error=str(e), checks=seen.get("run_checks"))
        model_calls += 1
        try:
            act = parse_action(raw)
        except ValueError as e:
            trace.append({"kind": "problem", "message": f"Model reply was malformed ({e}). Asking again."})
            note(f"[Controller] Invalid reply: {e}. Reply with exactly one JSON object.")
            continue

        name, reason = act["action"], str(act.get("reason", ""))[:300]
        if name == "final":
            missing = [t for t in TOOLS if t not in seen]
            if missing:
                trace.append({"kind": "problem", "message": f"Model tried to finish before using {missing}. Not allowed."})
                note(f"[Controller] Rejected: you must first run {missing} and receive the results.")
                continue
            rep = act.get("report") or {}
            report = {k: str(rep.get(k, "(not provided)")) for k in
                      ("requirement", "finding", "beginner_explanation", "next_step", "limitation")}
            trace.append({"kind": "final", "reason": reason, "next": "Report shown below."})
            return _result(case_id, task, model_name, trace, model_calls, tool_runs,
                           report=report, checks=seen["run_checks"])

        # tool request: validate case id and budget
        if act.get("case_id") != case_id:
            trace.append({"kind": "problem", "message": f"Model asked for case '{act.get('case_id')}' but '{case_id}' is selected. Rejected."})
            note(f"[Controller] Rejected: case_id must be exactly '{case_id}'.")
            continue
        if tool_runs >= MAX_TOOL_RUNS:
            note("[Controller] Tool budget used up. Give the final report.")
            continue
        try:
            result = TOOLS[name](case_id)
        except Exception as e:
            result = {"case_id": case_id, "status": "tool_error", "output": f"{type(e).__name__}: {e}"}
        tool_runs += 1
        seen[name] = result
        summary = (f"status={result.get('status')}, exit_code={result.get('exit_code')}"
                   if name == "run_checks" else f"read {len(result.get('requirements', []))} requirements, source and tests")
        trace.append({"kind": "tool", "action": name, "reason": reason, "summary": summary,
                      "result": result.get("output") if name == "run_checks" else
                      json.dumps({k: result[k] for k in ("requirements", "source_code")}, indent=1),
                      "next": "Result sent back to the model; it decides the next step."})
        note(f"[Observation from {name}] " + json.dumps(result))

    # Budget exhausted without a final answer: be honest, show only real evidence.
    chk = seen.get("run_checks")
    return _result(case_id, task, model_name, trace, model_calls, tool_runs, checks=chk,
                   error="The buddy hit its step limit before writing a report. The real evidence gathered is shown above.")
