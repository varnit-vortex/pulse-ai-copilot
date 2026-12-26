from fastapi.testclient import TestClient
from graph import run_pulse_agent
from guardrails import measure_word_overlap
from server import app


def test_unmeasured_scores_are_not_reported():
    assert measure_word_overlap('Hello!', '') is None
    client = TestClient(app)
    metrics = client.get('/api/triad-metrics').json()
    assert set(metrics) == {'benchmark_queries', 'note'}
    reply = client.post('/ask', json={'query': 'hi', 'session_id': 'test_reported_scores'}).json()
    assert reply['word_overlap_ratio'] is None


def test_rulebook_reply_reports_the_measured_ratio_under_its_own_name():
    res = run_pulse_agent('What are the OPD consultation timings?', session_id='test_reported_scores')
    text = ' '.join(d['content'] for d in res['retrieved_docs'])
    assert res['word_overlap_ratio'] == measure_word_overlap(res['final_response'], text)
    assert 0 < res['word_overlap_ratio'] < 1
    body = TestClient(app).post('/ask', json={'query': 'What are the OPD consultation timings?', 'session_id': 'test_reported_scores'}).json()
    assert body['word_overlap_ratio'] == res['word_overlap_ratio']
    assert 'groundedness_score' not in body
