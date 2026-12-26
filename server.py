# ==============================================================================
# File: server.py
# What this file does in plain English:
# This is PulseAI's FastAPI Web Server (the hospital's front reception desk)!
# It listens for incoming web/API requests, logs response latency to a trace
# file, validates inputs with Pydantic, triggers our 7-node LangGraph workflow
# on `/ask`, exposes patient triage + guidelines endpoints, and serves the HTML UI.
# ==============================================================================

import os, time, json
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Optional
from graph import SESSION_ID_PATTERN, run_pulse_agent
from tools import check_patient_triage_status

app = FastAPI(title='PulseAI Healthcare Operations Copilot', version='2.0.0')
STATIC_DIR = os.path.join(os.path.dirname(__file__), 'static')
LOG_FILE = os.path.join(os.path.dirname(__file__), 'data', 'logs', 'api_traces.jsonl')
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)


# Class: QueryRequest
# What it represents:
# A Pydantic checklist enforcing that every `/ask` call sends a valid query
# string and an optional session_id for conversation tracking. Unsafe session IDs
# are rejected with a 422 error because the ID becomes a file name.
class QueryRequest(BaseModel):
    """Schema validating inbound POST /ask JSON payloads."""
    query: str
    session_id: Optional[str] = Field(default=None, pattern=SESSION_ID_PATTERN)


# Function: log_requests
# What it does: Runs automatically around every HTTP request (middleware) to measure
# exact millisecond latency and append a structured audit entry to api_traces.jsonl.
@app.middleware('http')
async def log_requests(request: Request, call_next):
    """Measure per-request latency and append JSON-Lines audit logs."""
    start_time = time.time()
    response = await call_next(request)
    duration_ms = round((time.time() - start_time) * 1000, 2)
    log_entry = {'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'), 'method': request.method, 'path': request.url.path, 'status_code': response.status_code, 'latency_ms': duration_ms}
    with open(LOG_FILE, 'a') as f:
        f.write(json.dumps(log_entry) + '\n')
    return response


# Function: health_check
# What it does: Simple heartbeat showing that the web server answers. The other
# fields describe the setup; they are not live checks of each part.
@app.get('/health')
def health_check():
    """Return a heartbeat and a description of the setup."""
    return {'status': 'healthy', 'service': 'PulseAI Clinical Operations & RAG Copilot', 'version': '2.0.0', 'vector_engine': 'ChromaDB (Sentence-Based)', 'guardrails': 'Active (Aadhaar/ABHA Masking + Jailbreak Defense)', 'checkpointing': 'Not used by this server (separate demo: resilience_checkpoint.py)'}


# Function: ask_pulse_copilot
# What it does: Main AI endpoint — sends the user's question through our 7-node
# LangGraph pipeline and returns the grounded reply, masked query, and trace steps.
@app.post('/ask')
def ask_pulse_copilot(req: QueryRequest):
    """Invoke the PulseAI LangGraph workflow and return the grounded JSON response."""
    result = run_pulse_agent(user_query=req.query, session_id=req.session_id or 'pulse_web_user_01')
    return {'status': 'success', 'session_id': result.get('session_id'), 'sanitized_query': result.get('sanitized_query'), 'pii_redacted': result.get('pii_redacted'), 'intent': result.get('intent'), 'response': result.get('final_response'), 'reasoning_steps': result.get('reasoning_steps'), 'word_overlap_ratio': result.get('word_overlap_ratio'), 'turn_count': result.get('turn_count')}


# Function: get_patient_triage
# What it does: Direct REST endpoint allowing the UI to inspect any patient's
# vitals and ICU risk score by ID (e.g. GET /patient-triage/PLS-PAT-1004).
@app.get('/patient-triage/{record_id}')
def get_patient_triage(record_id: str):
    """Return triage telemetry and risk score for a specific patient record ID."""
    return check_patient_triage_status(record_id)


# Function: get_dataset
# What it does: Supplies the doctor dashboard with all 50 patient records along
# with their calculated risk scores and validation stats.
@app.get('/api/dataset')
def get_dataset():
    """Generate and return the scored 50-patient triage dataset plus summary stats."""
    from dataset import generate_patient_dataset, validate_dataset
    records = generate_patient_dataset()
    for r in records:
        r['risk_score'] = round((0.5 if r['flagged_for_critical_icu_review'] else 0.0) + min(r['days_admitted'], 30) / 30.0 * 0.5, 4)
        r['escalate'] = r['risk_score'] >= 0.65
    stats = validate_dataset(records)
    return {'records': records, 'stats': stats}


# Function: get_guidelines
# What it does: Returns the 12 hospital SOP policy documents so the dashboard can
# display the official rulebook side-by-side.
@app.get('/api/guidelines')
def get_guidelines():
    """Return the 12 clinical and operational SOP documents."""
    from knowledge_base import KB_DOCUMENTS
    return {'guidelines': KB_DOCUMENTS}


# Function: get_triad_metrics
# What it does: Returns the test questions. No quality scores are returned because
# none are measured.
@app.get('/api/triad-metrics')
def get_triad_metrics():
    """Return the benchmark questions without quality scores."""
    from evaluate_rag_triad import EVAL_BENCHMARK_QUERIES
    return {'benchmark_queries': EVAL_BENCHMARK_QUERIES, 'note': 'No quality scores are measured yet.'}


# Function: serve_dashboard
# What it does: Serves the main HTML dashboard page (`static/index.html`) when a
# doctor or patient opens http://127.0.0.1:8000 in their browser.
@app.get('/', response_class=HTMLResponse)
def serve_dashboard():
    """Serve the interactive PulseAI web frontend HTML."""
    index_path = os.path.join(STATIC_DIR, 'index.html')
    if os.path.exists(index_path):
        with open(index_path, 'r') as f:
            return f.read()
    return '<h1>PulseAI Server Running. Please add static/index.html</h1>'


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=8000)
