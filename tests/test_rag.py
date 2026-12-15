"""Offline regression tests; no Gemini key or network access required."""
from src.model import ProviderError, _parse_json_object, validate_grounded_response
from src.rag import answer_question
from src.hybrid_router import hybrid_route
from src.store import load_chunks, load_resources


def test_resources_and_chunks_load():
    resources = load_resources()
    chunks = load_chunks()
    assert len(resources) >= 7
    assert len(chunks) >= 7
    assert all(row['resource_id'] in resources for row in chunks)


def test_rih_24_7_answer_is_correctly_qualified():
    for mode in ('routing', 'standard'):
        r = answer_question('Is RIH available 24/7?', mode)
        assert r['status'] == 'answered'
        assert 'not a 24/7 walk-in office' in r['answer']
        assert '410-455-2542' in r['answer']
        assert r['steps'] == []
        assert r['sources']


def test_procedures_have_numbered_grounded_steps():
    examples = [
        ('How do I view my bill?', 7, 'sbs_account_inquiry'),
        ('How do I make an RIH appointment?', 2, 'rih_appointments'),
        ('How do I apply for housing?', 5, 'reslife_housing_application'),
        ('How do I register for classes?', 4, 'registrar_registration'),
        ('How do I replace my Retriever Card?', 3, 'retriever_card_replacement'),
    ]
    for question, count, resource_id in examples:
        for mode in ('routing', 'standard'):
            result = answer_question(question, mode)
            assert len(result['steps']) == count, (question, mode, result)
            assert [s['number'] for s in result['steps']] == list(range(1, count + 1))
            assert resource_id in [s['resource_id'] for s in result['sources']]
            assert all(resource_id in step['source_ids'] for step in result['steps'])


def test_conversational_next_step():
    initial = answer_question('How do I view my bill?')
    context = {'procedure_steps': initial['steps'], 'procedure_sources': initial['sources'], 'active_step': 0}
    next_step = answer_question('Next step', context=context)
    assert next_step['steps'][0]['number'] == 1
    assert 'Log in to myUMBC' in next_step['answer']
    explanation = answer_question('Explain step 2', context=context)
    assert explanation['steps'][0]['number'] == 2
    assert explanation['sources']


def test_no_grounding_means_no_invented_steps():
    result = answer_question('How do I apply for a fictional asteroid parking pass?')
    # If matching text was found, it must have a grounded source ID and real steps.
    for step in result.get('steps', []):
        assert step['source_ids']
        assert any(s['resource_id'] in step['source_ids'] for s in result['sources'])


def test_private_information_guard():
    result = answer_question('What is my account balance?')
    assert result['status'] == 'private_data'
    assert not result['steps']


def test_hybrid_router_separates_academic_from_campus():
    assert hybrid_route('Is RIH available 24/7?')['type'] == 'campus_rag'
    assert hybrid_route('Explain a Gaussian distribution')['type'] == 'general'
    assert hybrid_route('current weather in Baltimore')['type'] == 'live'


def test_provider_failure_preserves_source_based_steps():
    class BrokenGenerator:
        def generate(self, question, retrieved, conversation=None):
            raise ProviderError('Provider HTTP 429. Check API key, quota, endpoint and model access')
    r = answer_question('How do I view my bill?', generator=BrokenGenerator())
    assert r['status'] == 'answered'
    assert len(r['steps']) == 7
    assert '429' in r['provider_error']
    assert r['answer'].startswith('Here are the steps')


def test_invalid_model_step_is_rejected():
    retrieved = [{'resource_id': 'one', 'text': '1. Log in to myUMBC.\n2. Select Profile.'}]
    response = {'answer': 'Here are the steps', 'source_ids': ['one'], 'steps': [
        {'text': 'Send your password to an unrelated website.', 'source_ids': ['one'],
         'evidence_quote': 'Send your password to an unrelated website.'},
        {'text': 'Log in to myUMBC.', 'source_ids': ['one'], 'evidence_quote': 'Log in to myUMBC.'}
    ]}
    parsed = validate_grounded_response(response, retrieved)
    assert len(parsed['steps']) == 1
    assert 'Log in' in parsed['steps'][0]['text']


def test_duplicate_resource_chunks_support_quote():
    retrieved = [
        {'resource_id': 'one', 'text': '1. Log in to myUMBC.'},
        {'resource_id': 'one', 'text': '2. Select Billing.'},
    ]
    parsed = validate_grounded_response({'answer': 'Follow the steps', 'source_ids': ['one'], 'steps': [
        {'text': 'Log in to myUMBC.', 'source_ids': ['one'], 'evidence_quote': 'Log in to myUMBC.'},
    ]}, retrieved)
    assert len(parsed['steps']) == 1


def test_model_json_parsing():
    assert _parse_json_object('```json\n{"answer":"OK"}\n```')['answer'] == 'OK'


def test_one_word_match_is_not_an_answer():
    r = answer_question('Which dorm is best for freshmen at UMBC?')
    assert r['status'] == 'unsupported'
    assert 'Gemini answers' in r['answer']


def test_how_to_cancel_is_not_blocked_as_an_action():
    assert answer_question('How do I cancel my housing contract?')['status'] != 'action_unavailable'
    assert answer_question('Cancel my housing contract')['status'] == 'action_unavailable'
