from fastapi.testclient import TestClient
from guardrails import validate_output_groundedness
from server import app


def test_unmeasured_scores_are_not_reported():
    assert validate_output_groundedness('Hello!', '') is None
    client = TestClient(app)
    metrics = client.get('/api/triad-metrics').json()
    assert set(metrics) == {'benchmark_queries', 'note'}
    reply = client.post('/ask', json={'query': 'hi', 'session_id': 'test_reported_scores'}).json()
    assert reply['groundedness_score'] is None
