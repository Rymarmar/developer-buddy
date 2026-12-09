import json
import os
from pathlib import Path

import streamlit as st

from agent import DEFAULT_TASK, MAX_MODEL_CALLS, MAX_TOOL_RUNS, gemini_caller, run_agent

ROOT = Path(__file__).resolve().parent
REPLAYS = ROOT / "saved_runs"
REPLAYS.mkdir(exist_ok=True)
CASES = ["calculator", "task_counter", "average (optional extra)"]

st.set_page_config(page_title="Inspector Bugsby", page_icon="🕵️")


def secret(name, default=None):
    try:
        return st.secrets[name]
    except Exception:
        return os.environ.get(name, default)


@st.cache_resource
def cache():
    return {}


def fresh_enough(res, seconds=600):
    """Only reuse a cached live result for 10 minutes; after that, run live again."""
    from datetime import datetime
    try:
        return (datetime.now() - datetime.fromisoformat(res["timestamp"])).total_seconds() < seconds
    except Exception:
        return False


def reset():
    for k in ("result", "replay"):
        st.session_state.pop(k, None)
    st.session_state["task"] = DEFAULT_TASK


def clear_result():
    st.session_state.pop("result", None)
    st.session_state.pop("replay", None)


def plain_summary(status, excerpt):
    """Plain-words line built ONLY from the real test output (not from the AI)."""
    import re
    passed = re.search(r"(\d+) passed", excerpt or "")
    failed = re.search(r"(\d+) failed", excerpt or "")
    if status.startswith("passed"):
        n = passed.group(1) if passed else "all"
        return f"Good news: {n} supplied test(s) passed. That is evidence the code meets those checks, not proof it is perfect."
    if status.startswith("failed") and failed:
        lines = re.findall(r"FAILED \S+::(\S+) - (.*)", excerpt or "")
        detail = "; ".join(f"`{t}` ({m.strip()})" for t, m in lines)
        return (f"Inspector Bugsby finished the investigation. {failed.group(1)} supplied test failed and "
                f"{passed.group(1) if passed else 0} passed. A failed test means the code did not do what the "
                f"requirement expects - it does not mean you clicked something wrong. Failing: {detail}")
    return "The checks did not run properly, so this is not a confirmed bug in the sample program."


st.session_state.setdefault("task", DEFAULT_TASK)
st.title("🕵️ Inspector Bugsby, Bug Detective")
st.write(
    "I'm a small AI agent that investigates a tiny Python program for beginners. "
    "I read the requirements, run the real tests, and explain only what the evidence shows."
)

case_label = st.selectbox("Classroom example", CASES, key="case", on_change=clear_result)
case_id = case_label.split(" ")[0]
st.text_area("What should I do?", key="task", height=80)
c1, c2, c3 = st.columns(3)
run = c1.button("Run my buddy", type="primary")
c2.button("Reset", on_click=reset)
replay = c3.button("Replay a saved run")

model = secret("MODEL_NAME", "gemini-2.5-flash")

if run:
    clear_result()
    task = st.session_state["task"].strip() or DEFAULT_TASK
    key = (case_id, task, model)
    api_key = secret("GEMINI_API_KEY")
    if key in cache() and fresh_enough(cache()[key]):
        res = dict(cache()[key]); res["cached"] = True
        st.session_state["result"] = res
    elif not api_key:
        st.session_state["result"] = {"case_id": case_id, "error": "No model credential is configured, so I can't run live. Try 'Replay a saved run'.", "trace": []}
    else:
        with st.spinner("Investigating with real tools..."):
            res = run_agent(case_id, task, gemini_caller(api_key, model), model)
        st.session_state["result"] = res
        if not res.get("error"):
            cache()[key] = res
            if task == DEFAULT_TASK:  # becomes the saved replay when run locally and committed
                (REPLAYS / f"{case_id}.json").write_text(json.dumps(res, indent=2))

if replay:
    clear_result()
    f = REPLAYS / f"{case_id}.json"
    if f.exists():
        st.session_state["replay"] = json.loads(f.read_text())
    else:
        st.warning("No saved replay exists for this case yet.")

res = st.session_state.get("replay") or st.session_state.get("result")
if res and res.get("case_id") == case_id:
    if st.session_state.get("replay"):
        st.warning(f"📼 SAVED REPLAY - NOT a fresh run. Recorded {res['timestamp']} with {res['model']}.")
    elif res.get("cached"):
        st.info("Showing the result of an identical live run from earlier (cached).")
    if res.get("error"):
        st.error(res["error"] + " You can use 'Replay a saved run' as a clearly labeled fallback.")

    if res.get("trace"):
        st.subheader("Activity trace")
        st.caption(f"Model calls: {res['model_calls']}/{MAX_MODEL_CALLS} | Tool runs: {res['tool_runs']}/{MAX_TOOL_RUNS}")
        for i, t in enumerate(res["trace"], 1):
            if t["kind"] == "tool":
                with st.expander(f"Step {i}: {t['action']}({res['case_id']}) - {t['summary']}"):
                    st.markdown(f"**Why:** {t['reason']}")
                    st.code(t["result"], language="text")
                    st.markdown(f"**Next:** {t['next']}")
            elif t["kind"] == "problem":
                st.warning(f"Step {i}: {t['message']}")
            else:
                st.success(f"Step {i}: Ready to report - {t['reason']}")

    if res.get("report"):
        r = res["report"]
        st.subheader("Report")
        st.markdown(f"**Case:** `{res['case_id']}`")
        st.markdown(f"**Relevant requirement:** {r['requirement']}")
        st.markdown("#### 🔎 Observed evidence (from the real test run)")
        st.markdown(f"**Test status:** {res['observed_status']}")
        st.info(plain_summary(res["observed_status"], res["excerpt"]))
        st.code(res["excerpt"], language="text")
        st.markdown("#### 💡 Interpretation and suggestions (from the AI)")
        st.markdown(f"**Most important finding:** {r['finding']}")
        st.markdown(f"**In plain words:** {r['beginner_explanation']}")
        st.markdown(f"**Suggested next step:** {r['next_step']}")
        st.markdown(f"**Limitation:** {r['limitation']}")
        st.caption("Suggestions are not applied to any file. The developer decides what to change.")
