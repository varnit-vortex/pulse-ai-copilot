import os
import pytest
import graph
from fastapi.testclient import TestClient
from graph import conversation_path, new_state, output_guardrail_node, run_pulse_agent
from server import app

client = TestClient(app)
BAD_IDS = [
    '../escaped', '../../escaped', '/tmp/escaped', '..\\escaped', 'a/b', '..', '.', '',
    'name.json', 'has space', 'line\n', 'null\x00byte', '%2e%2e%2fescaped', 'सत्र', 'a' * 65,
]


@pytest.fixture
def chat_dir(tmp_path, monkeypatch):
    folder = tmp_path / 'outer' / 'conversations'
    monkeypatch.setattr(graph, 'CONVERSATION_DIR', str(folder))
    return folder


@pytest.mark.parametrize('bad', BAD_IDS)
def test_unsafe_session_id_is_rejected_and_writes_nothing(chat_dir, tmp_path, bad):
    assert client.post('/ask', json={'query': 'hi', 'session_id': bad}).status_code == 422
    with pytest.raises(ValueError):
        run_pulse_agent('hi', session_id=bad)
    # The node that writes the file also refuses, even if the entry checks are skipped
    state = new_state('hi', 'safe')
    state['session_id'] = bad
    with pytest.raises(ValueError):
        output_guardrail_node(state)
    assert [p for p in tmp_path.rglob('*') if p.is_file()] == []


@pytest.mark.parametrize('good', ['pulse_user_session', 'pulse_staff_session', 'A-1', 'a' * 64])
def test_safe_session_id_is_saved_in_the_chat_folder(chat_dir, tmp_path, good):
    assert client.post('/ask', json={'query': 'hi', 'session_id': good}).status_code == 200
    assert [p for p in tmp_path.rglob('*') if p.is_file()] == [chat_dir / f'{good}.json']
    assert os.path.dirname(conversation_path(good)) == str(chat_dir)


@pytest.mark.parametrize('body', [{'query': 'hi'}, {'query': 'hi', 'session_id': None}])
def test_missing_session_id_uses_the_default(chat_dir, body):
    assert client.post('/ask', json=body).json()['session_id'] == 'pulse_web_user_01'
    assert (chat_dir / 'pulse_web_user_01.json').exists()
