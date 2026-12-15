"""Live news tests use mocked UMBC HTML; no network required."""
import httpx
from src.hybrid_router import hybrid_route
from src.live_news import (
    NEWS_INDEX, NewsUnavailable, parse_story_index, fetch_latest_stories, answer_live_news,
)

HTML = '''
<html><body><nav><h2><a href="/stories/all/">All Stories</a></h2></nav>
<main>
  <article><div>Stories</div><h2><a href="/stories/embracing-our-neighbors/">Embracing our neighbors: A UMBC community story</a></h2><p>Oct 23, 2026</p></article>
  <article><h2><a href="https://www.umbc.edu/stories/literacy-research/">Building on early childhood literacy research at UMBC</a></h2><time datetime="2026-10-13">Oct 13, 2026</time></article>
  <article><h2><a href="/stories/more-research/">UMBC research team reports important new results</a></h2><p>Oct 13, 2026</p></article>
  <article><h2><a href="https://example.com/stories/evil/">Sponsored off-campus link</a></h2><p>Oct 28, 2026</p></article>
</main></body></html>
'''


def _client(html=HTML, status=200):
    return httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(status, text=html, request=request)))


def test_story_parser_dated_official_only():
    result = parse_story_index(HTML)
    assert len(result) == 3
    assert result[0]['date'] == '2026-10-23'
    assert result[0]['url'].startswith('https://umbc.edu/stories/')
    assert all('example.com' not in article['url'] for article in result)


def test_live_news_includes_article_links_and_dates():
    with _client() as client:
        result = answer_live_news('What is the latest news published by UMBC?', client)
    assert result['status'] == 'answered'
    assert '2026-10-23' in result['answer']
    assert 'Embracing our neighbors' in result['answer']
    assert 'https://umbc.edu/stories/' in result['answer']
    assert result['checked_at']
    assert result['sources'][0]['url'] == NEWS_INDEX


def test_live_network_failure_shows_no_stale_news():
    with _client(status=503) as client:
        result = answer_live_news('latest news at UMBC', client)
    assert result['status'] == 'unavailable'
    assert result['path'].endswith('fetch failed')
    assert 'Embracing our neighbors' not in result['answer']
    assert result['sources'][0]['url'] == NEWS_INDEX


def test_news_router_and_other_live_requests():
    for q in [
        'What is the latest news published by UMBC?',
        'Show recent articles about Residential Life',
        'What are the latest Career Center announcements?',
    ]:
        assert hybrid_route(q)['type'] == 'umbc_news'
    assert hybrid_route('current weather in Baltimore')['type'] == 'live'
    assert hybrid_route('Is RIH available 24/7?')['type'] == 'campus_rag'


def test_topic_query_does_not_fake_news_matches():
    with _client() as client:
        result = answer_live_news('What are the latest Residential Life announcements?', client)
    assert result['status'] == 'answered'
    assert 'could not verify' in result['answer']
    assert 'This does not mean' in result['answer']
