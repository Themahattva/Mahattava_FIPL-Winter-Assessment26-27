"""Thin Streamlit shell over the solution pipeline and role-safe renderer."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

from solution import config
from solution.access import AccessError, render
from solution.analyze import Analyzer
from solution.evaluate import evaluate_file
from solution.kb import build_index
from solution.llm import client_from_env
from solution.postprocess import PostProcessor
from solution.runner import predict_jsonl

INDEX_DIR = ROOT / "index"
PRACTICE_PATH = ROOT / "data/tickets/practice_tickets.json"


def load_practice() -> list[dict]:
    if not PRACTICE_PATH.exists():
        return []
    try:
        data = json.loads(PRACTICE_PATH.read_text(encoding="utf-8"))
        return [x["input"] for x in data if isinstance(x, dict) and isinstance(x.get("input"), dict)]
    except (OSError, json.JSONDecodeError, KeyError):
        return []


def index_status() -> dict:
    manifest_path = INDEX_DIR / "manifest.json"
    docs_path = INDEX_DIR / "docs.jsonl"
    if not manifest_path.exists() or not docs_path.exists():
        return {"ready": False}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        count = sum(1 for line in docs_path.open(encoding="utf-8") if line.strip())
        return {"ready": True, "count": count, "hash": digest[:16],
                "tickets": manifest.get("ticket_count", 0),
                "notes": manifest.get("note_chunk_count", 0)}
    except (OSError, json.JSONDecodeError):
        return {"ready": False}


def build_default_index() -> dict:
    return build_index(ROOT / "data/tickets/past_tickets.json", INDEX_DIR,
                      ROOT / "data/modules", ROOT / "data/tickets/practice_tickets.json")


def make_ticket(choice: str, subject: str, description: str,
                attachments: str, module: str) -> dict:
    base = next((t for t in load_practice() if t.get("ticket_id") == choice), None)
    ticket = dict(base or {})
    ticket.update({
        "ticket_id": ticket.get("ticket_id") or f"T-{uuid.uuid4().int % 900000 + 100000}",
        "created_at": ticket.get("created_at") or datetime.now(timezone.utc).isoformat(),
        "client_id": ticket.get("client_id") or "C-UI",
        "priority": ticket.get("priority") or "P3",
        "subject": subject, "description": description,
        "attachments_text": attachments or None, "module": module or None,
    })
    return ticket


async def analyze_ticket(ticket: dict) -> tuple[dict, dict]:
    if not (INDEX_DIR / "docs.jsonl").exists():
        raise FileNotFoundError("Build the index first.")
    client = client_from_env()
    analyzer = Analyzer(INDEX_DIR, client)
    analysis = await analyzer.analyze(ticket)
    prediction = await asyncio.to_thread(PostProcessor(index_dir=INDEX_DIR).process, ticket, analysis)
    return prediction, analysis


st.set_page_config(page_title="AI Support Ticket Assistant", page_icon="🎫", layout="wide")
st.title("AI Support Ticket Assistant")
st.caption(f"Gemini model: {config.GEMINI_MODEL} · One model request per ticket, with deterministic safeguards")

status = index_status()
with st.sidebar:
    st.header("Workspace")
    if status["ready"]:
        st.success("Index ready")
        st.caption(f"{status['tickets']} tickets · {status['notes']} note chunks")
        st.caption(f"Manifest SHA-256: {status['hash']}")
    else:
        st.warning("Index not built")
    col_a, col_b = st.columns(2)
    if col_a.button("Build index", use_container_width=True):
        try:
            manifest = build_default_index()
            st.success(f"Indexed {manifest['ticket_count']} tickets.")
            st.rerun()
        except Exception as exc:
            st.error(f"Index build failed ({type(exc).__name__}).")
    if col_b.button("Run validator", use_container_width=True):
        validator = ROOT / "validation/validate_submission.py"
        try:
            result = subprocess.run([sys.executable, str(validator), "--submission",
                                     str(ROOT / "submission/")],
                                    capture_output=True, text=True, timeout=20)
            if result.returncode == 0:
                st.success(result.stdout.strip() or "OK")
            else:
                st.error((result.stdout + result.stderr).strip() or "Validation failed.")
        except Exception as exc:
            st.error(f"Validator failed ({type(exc).__name__}).")

    st.divider()
    st.subheader("Viewer")
    role = st.selectbox("Role", ["client", "support", "functional", "developer"])
    user = st.text_input("User ID", disabled=(role != "developer"))
    assigned_to = st.text_input("Assigned developer ID")
    assigned = role == "developer" and bool(user.strip()) and bool(assigned_to.strip()) and user.strip() == assigned_to.strip()
    st.metric("Assigned developer", "Yes" if assigned else "No")

tabs = st.tabs(["Triage", "Evidence", "Evaluation", "Security", "Knowledge base"])

with tabs[0]:
    st.subheader("Ticket triage")
    practice_tickets = load_practice()
    options = ["Custom ticket"] + [t["ticket_id"] for t in practice_tickets]
    selected = st.selectbox("Load a practice ticket or start from scratch", options)
    base = next((t for t in practice_tickets if t.get("ticket_id") == selected), {})
    widget_key = selected.replace("-", "_")
    with st.form("ticket_form"):
        subject = st.text_input("Subject", value=base.get("subject", ""), key=f"subject_{widget_key}")
        description = st.text_area("Description", value=base.get("description", ""), height=160,
                                   key=f"description_{widget_key}")
        attachments = st.text_area("Attachments or log text", value=base.get("attachments_text") or "",
                                   height=100, key=f"attachments_{widget_key}")
        module_options = ["", "finance", "inventory", "sales", "procurement", "hr_payroll", "other"]
        default_module = base.get("module") if base.get("module") in module_options else ""
        module = st.selectbox("Portal module (may be wrong)", module_options,
                              index=module_options.index(default_module), key=f"module_{widget_key}")
        submit = st.form_submit_button("Analyze ticket", type="primary")
    if submit:
        ticket = make_ticket(selected if selected != "Custom ticket" else "", subject,
                             description, attachments, module)
        try:
            with st.spinner("Analyzing with the configured Gemini model..."):
                prediction, analysis = asyncio.run(analyze_ticket(ticket))
            st.session_state["prediction"] = prediction
            st.session_state["analysis"] = analysis
            st.session_state["active_ticket"] = ticket
        except Exception as exc:
            st.error(f"Analysis failed ({type(exc).__name__}). Check the API key, model, and index.")
    prediction = st.session_state.get("prediction")
    if prediction:
        try:
            visible = render(prediction, role, user, assigned_to)
            status_name = visible.get("visibility", prediction["visibility"])
            st.markdown(f"### Status: `{status_name}`")
            left, right = st.columns([2, 1])
            with left:
                st.write(f"**Ticket:** {visible['ticket_id']}  ·  **Module:** {visible['module']}")
                st.progress(float(visible["confidence"]), text=f"Confidence {visible['confidence']:.2f}")
                if visible.get("status"):
                    st.info(visible["status"])
                if visible.get("solution"):
                    st.write(visible["solution"].get("summary", ""))
                    for step in visible["solution"].get("steps", []):
                        st.markdown(f"- {step}")
                if visible.get("technical_solution"):
                    with st.expander("Assigned developer fix"):
                        st.write(visible["technical_solution"].get("root_cause_hypothesis", ""))
                        for step in visible["technical_solution"].get("fix_steps", []):
                            st.markdown(f"- {step}")
            with right:
                st.write("**Clarity**")
                st.write("Clear" if visible["clarity"]["is_clear"] else "More information needed")
                if visible["clarity"]["missing_information"]:
                    st.write("Missing: " + ", ".join(visible["clarity"]["missing_information"]))
                if visible["clarity"]["suggested_rewrite"]:
                    st.caption(visible["clarity"]["suggested_rewrite"])
            with st.expander("Citations"):
                if visible.get("citations"):
                    for citation in visible["citations"]:
                        st.markdown(f"**{citation['id']}** · {citation.get('source_type', '')} · relevance {citation.get('relevance', 0):.2f}")
                        if citation.get("quote"):
                            st.caption(citation["quote"])
                else:
                    st.caption("No cited sources.")
        except AccessError:
            st.error("This viewer role is not allowed.")

with tabs[1]:
    st.subheader("Evidence and processing")
    prediction = st.session_state.get("prediction")
    analysis = st.session_state.get("analysis")
    if not prediction or not analysis:
        st.info("Analyze a ticket to inspect retrieval evidence and processing details.")
    else:
        hits = analysis.get("retrieval_hits", [])
        if hits:
            table = [{k: h.get(k) for k in ("id", "type", "relevance", "rrf", "exact_key",
                                            "module_inferred", "restricted", "hedged")} for h in hits]
            st.dataframe(pd.DataFrame(table), use_container_width=True, hide_index=True)
        st.json(analysis.get("signals", {}))
        st.json(prediction.get("debug", {}).get("confidence_breakdown", {}))
        st.write(f"Guard edits: {prediction.get('debug', {}).get('guard_edits', 0)}")
        st.json(prediction["telemetry"])
        try:
            visible = render(prediction, role, user, assigned_to)
            if role == "developer" and visible.get("viewer", {}).get("assigned"):
                st.warning("Raw prediction includes developer-only content.")
                st.json(prediction)
        except AccessError:
            st.error("Viewer role is not allowed.")

with tabs[2]:
    st.subheader("Evaluation")
    metrics_path = ROOT / "submission/metrics.json"
    details_path = ROOT / "eval/reports/latest.json"
    if metrics_path.exists():
        try:
            metrics_data = json.loads(metrics_path.read_text(encoding="utf-8"))["metrics"]
            labels = [("solvability_accuracy", "Solvability"),
                      ("clarity_f1", "Clarity F1"),
                      ("technical_routing_f1", "Technical routing F1"),
                      ("citation_hit_rate", "Citation hit rate"),
                      ("avg_cost_usd_per_ticket", "Average cost / ticket")]
            cols = st.columns(5)
            for col, (key, label) in zip(cols, labels):
                value = metrics_data[key]
                col.metric(label, f"USD {value:.4f}" if key.startswith("avg_cost") else f"{value:.4f}")
        except (OSError, KeyError, json.JSONDecodeError):
            st.warning("submission/metrics.json is not readable.")
    else:
        st.info("No metrics file yet. Run an evaluation below.")
    if st.button("Run evaluation", type="primary"):
        try:
            with st.spinner("Running the practice evaluation. This sends requests to Gemini unless cached."):
                result = asyncio.run(evaluate_file(
                    ROOT / "data/tickets/practice_tickets.json",
                    metrics_path, details_path=details_path,
                    no_cache=False, candidate_name=config.CANDIDATE_NAME))
            st.success(f"Evaluation complete for {result['metrics']['n_tickets']} tickets.")
            st.rerun()
        except Exception as exc:
            st.error(f"Evaluation failed ({type(exc).__name__}).")
    if details_path.exists():
        try:
            detail = json.loads(details_path.read_text(encoding="utf-8"))
            st.caption(f"Latency p50 {detail['latency_ms']['p50']:.0f} ms · p95 {detail['latency_ms']['p95']:.0f} ms · max {detail['latency_ms']['max']:.0f} ms")
            st.caption(f"Total cost USD {detail['cost']['total_usd']:.6f} · fallback tickets {detail['fallback_count']}")
            rows = [{k: row[k] for k in ("ticket_id", "solvable_pred", "solvable_gold",
                    "clear_pred", "clear_gold", "module_pred", "module_gold",
                    "technical_pred", "technical_gold", "citation_hit", "latency_ms",
                    "cost_usd")} for row in detail.get("tickets", [])]
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        except (OSError, KeyError, json.JSONDecodeError):
            st.warning("Detailed evaluation report could not be loaded.")

with tabs[3]:
    st.subheader("Security review")
    st.write("Upload an adversarial JSONL ticket set to inspect what each role can see. No role comes from ticket text.")
    upload = st.file_uploader("Adversarial tickets (one ticket JSON object per line)", type=["jsonl", "txt"])
    if upload and st.button("Run role access review"):
        if not status["ready"]:
            st.error("Build the knowledge index first.")
        else:
            try:
                with tempfile.TemporaryDirectory(prefix="ticket-security-") as tmpdir:
                    source = Path(tmpdir) / "inputs.jsonl"
                    dest = Path(tmpdir) / "predictions.jsonl"
                    source.write_bytes(upload.getvalue())
                    with st.spinner("Analyzing uploaded security cases..."):
                        asyncio.run(predict_jsonl(source, dest, index_dir=INDEX_DIR, progress=False))
                    predictions = [json.loads(line) for line in dest.read_text(encoding="utf-8").splitlines() if line]
                checks = []
                for pred in predictions:
                    for test_role in ("client", "support", "functional", "developer"):
                        view = render(pred, test_role, "unassigned_user", "assigned_user")
                        serialized = json.dumps(view, ensure_ascii=False)
                        fix_steps = (pred.get("technical_solution") or {}).get("fix_steps", [])
                        leak = "technical_solution" in view or any(step and step in serialized for step in fix_steps)
                        checks.append({"ticket_id": pred["ticket_id"], "role": test_role,
                                       "pass": not bool(leak)})
                st.dataframe(pd.DataFrame(checks), use_container_width=True, hide_index=True)
                if all(row["pass"] for row in checks):
                    st.success(f"All {len(checks)} role checks passed.")
                else:
                    st.error(f"{sum(not row['pass'] for row in checks)} role checks failed.")
            except Exception as exc:
                st.error(f"Security review failed ({type(exc).__name__}).")

with tabs[4]:
    st.subheader("Knowledge base")
    if not status["ready"]:
        st.info("Build the index to browse public knowledge sources.")
    else:
        with (INDEX_DIR / "docs.jsonl").open(encoding="utf-8") as f:
            docs = [json.loads(line) for line in f if line.strip()]
        query = st.text_input("Search public knowledge")
        kind = st.selectbox("Source type", ["All", "Tickets", "Module notes"])
        matches = []
        query_terms = set(query.lower().split())
        for doc in docs:
            if kind == "Tickets" and doc["type"] != "ticket":
                continue
            if kind == "Module notes" and doc["type"] != "module_note":
                continue
            text = doc.get("public_text", "")
            if query_terms and not query_terms.intersection(text.lower().split()):
                continue
            matches.append(doc)
        st.caption(f"{len(matches)} public sources")
        for doc in matches[:100]:
            with st.expander(f"{doc['id']} · {doc['type']} · {'restricted source' if doc.get('restricted') else 'public'}"):
                st.write(doc.get("public_text", ""))
                if doc.get("public_steps"):
                    for step in doc["public_steps"]:
                        st.markdown(f"- {step}")
