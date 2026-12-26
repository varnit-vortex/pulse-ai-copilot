import json
import os
import uuid
import pytest
import graph
import resilience_checkpoint
from graph import new_state, run_pulse_agent
from guardrails import mask_pii

RAW_IDS = [
    '9876 5432 1098', '9876-5432-1098', '987654321098',
    '12-3456-7890-1234', '12 3456 7890 1234',
    'ABCDE1234F', 'abcde1234f',
    '9876543210', '+919876543210', '+91 98765 43210', '98765 43210', '987-654-3210', '09876543210',
]


@pytest.mark.parametrize('raw', RAW_IDS)
def test_ids_are_masked_before_the_graph_and_in_saved_chat(raw):
    text = f'My number is {raw}, what are the OPD timings?'
    state = new_state(text, 's')
    assert 'user_query' not in state
    assert raw not in json.dumps(state)

    session = f'test_privacy_{uuid.uuid4().hex}'
    path = os.path.join(os.path.dirname(graph.__file__), 'data', 'conversations', f'{session}.json')
    try:
        res = run_pulse_agent(text, session_id=session)
        with open(path) as f:
            saved = f.read()
    finally:
        if os.path.exists(path):
            os.remove(path)
    assert raw not in saved
    assert '_REDACTED]' in saved
    assert 'user_query' not in saved
    assert sum(res['pii_redacted'].values()) == 1


@pytest.mark.parametrize('text', [
    'Check PLS-PAT-1004', 'SpO2 90 HR 85 BP 120 temp 99', 'Admitted 2026-12-26 at 10:30', 'See KB-DOC-001',
])
def test_ordinary_numbers_are_not_masked(text):
    assert mask_pii(text)[0] == text


def test_checkpoint_database_never_holds_the_raw_message(tmp_path, monkeypatch):
    monkeypatch.setattr(resilience_checkpoint, 'DB_PATH', str(tmp_path / 'checkpoints.sqlite'))
    resilience_checkpoint.run_checkpoint_interruption_demo()
    stored = b''.join(p.read_bytes() for p in tmp_path.iterdir())
    assert b'[AADHAAR_REDACTED]' in stored
    assert b'9876 5432 1098' not in stored
