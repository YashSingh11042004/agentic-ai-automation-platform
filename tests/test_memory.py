"""Tests for backend/memory: tokenizer and BM25, episodic store, working buffer and summarizer."""

import json
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))

from memory.store import (  # noqa: E402
    FORMAT_VERSION,
    EpisodicMemoryStore,
    MemoryStoreError,
    bm25_scores,
    tokenize,
)
from memory.summarizer import ExtractiveSummarizer  # noqa: E402
from memory.working import (  # noqa: E402
    ContextOverflowError,
    WorkingMemory,
    estimate_tokens,
)


class FakeClock:
    """Manually advanced clock used for TTL and ordering tests."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


# ---------------------------------------------------------------- tokenizer and BM25


def test_tokenize_lowercases_drops_stopwords_and_folds_plurals():
    assert tokenize("The Reports are in the DATABASE and reports") == ["report", "database", "report"]
    assert tokenize("queries") == ["query"]
    assert tokenize("glass") == ["glass"]


def test_tokenize_keeps_unicode_letters_and_ignores_punctuation():
    assert tokenize("Café naïve!!! ... 42") == ["café", "naïve", "42"]
    assert tokenize("the and of") == []
    assert tokenize("") == []


def test_bm25_ranks_repeated_query_terms_higher_and_zeroes_missing_terms():
    documents = [tokenize("apple banana"), tokenize("banana banana cherry"), tokenize("cherry kiwi")]
    scores = bm25_scores(["banana"], documents)
    assert scores[1] > scores[0] > 0
    assert scores[2] == 0.0
    assert bm25_scores(["zzz"], [tokenize("abc")]) == [0.0]


def test_bm25_rare_terms_outweigh_common_terms():
    documents = [tokenize("alpha common"), tokenize("beta common"), tokenize("gamma common")]
    rare = bm25_scores(["alpha"], documents)[0]
    common = bm25_scores(["common"], documents)[0]
    assert rare > common


def test_bm25_handles_empty_corpus_and_rejects_bad_parameters():
    assert bm25_scores(["a"], []) == []
    with pytest.raises(ValueError):
        bm25_scores(["a"], [["a"]], k1=0)
    with pytest.raises(ValueError):
        bm25_scores(["a"], [["a"]], b=2.0)


# ---------------------------------------------------------------- episodic store


def test_add_get_list_delete_with_tags_and_ordering():
    clock = FakeClock()
    store = EpisodicMemoryStore(clock=clock)
    first = store.add("first note", tags=["Work"], record_id="a")
    clock.now += 1
    second = store.add("second note", tags=["home", "work"])
    assert first.tags == ("work",)
    assert store.get("a").text == "first note"
    assert store.get("missing") is None
    assert [record.id for record in store.list()] == ["a", second.id]
    assert [record.id for record in store.list(tag="WORK")] == ["a", second.id]
    assert [record.id for record in store.list(tag="home")] == [second.id]
    assert store.delete("a") is True
    assert store.delete("a") is False
    assert "a" not in store
    assert second.id in store
    assert len(store) == 1


def test_add_rejects_invalid_input():
    store = EpisodicMemoryStore()
    with pytest.raises(ValueError):
        store.add("   ")
    with pytest.raises(ValueError):
        store.add(42)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        store.add("x" * 20001)
    with pytest.raises(ValueError):
        store.add("ok", tags=["bad tag!"])
    with pytest.raises(TypeError):
        store.add("ok", tags="work")
    with pytest.raises(ValueError):
        store.add("ok", metadata={"when": object()})
    with pytest.raises(ValueError):
        store.add("ok", ttl=-5)
    store.add("first", record_id="dup")
    with pytest.raises(ValueError, match="already exists"):
        store.add("second", record_id="dup")


def test_ttl_expiry_hides_records_from_get_list_and_search():
    clock = FakeClock(100.0)
    store = EpisodicMemoryStore(clock=clock)
    short = store.add("short lived revenue note", ttl=10, record_id="short")
    store.add("durable revenue note", ttl=1000, record_id="durable")
    clock.now = 105.0
    assert store.get("short") is not None
    clock.now = 110.0
    assert store.get("short") is None
    assert short.is_expired(clock.now)
    assert [record.id for record in store.list()] == ["durable"]
    assert [hit.record.id for hit in store.search("revenue")] == ["durable"]
    assert len(store) == 1


def test_default_ttl_applies_and_purge_reports_expired_records():
    clock = FakeClock(0.0)
    store = EpisodicMemoryStore(clock=clock, default_ttl=5)
    store.add("one")
    store.add("two")
    store.add("three", ttl=500)
    clock.now = 10.0
    assert store.purge_expired() == 2
    assert store.purge_expired() == 0
    assert len(store) == 1


def test_search_ranks_relevant_records_and_applies_filters():
    store = EpisodicMemoryStore()
    store.add("The quarterly revenue report shows strong growth", tags=["finance"], record_id="q")
    store.add("Cats enjoy sleeping in sunny windows", record_id="cats")
    store.add("Revenue forecasts for next year are optimistic", record_id="fc")
    hits = store.search("revenue growth", k=5)
    assert hits[0].record.id == "q"
    assert "cats" not in [hit.record.id for hit in hits]
    assert all(hit.score > 0 for hit in hits)
    assert [hit.record.id for hit in store.search("revenue", tag="finance")] == ["q"]
    assert len(store.search("revenue", k=1)) == 1
    assert store.search("growth", min_score=1000.0) == []
    assert store.search("the and of") == []
    assert EpisodicMemoryStore().search("anything") == []


def test_search_argument_validation():
    store = EpisodicMemoryStore()
    store.add("some content")
    with pytest.raises(TypeError):
        store.search(None)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        store.search("content", k=0)
    with pytest.raises(ValueError):
        EpisodicMemoryStore(default_ttl=0)
    with pytest.raises(ValueError):
        EpisodicMemoryStore(b=1.5)


def test_save_and_reload_round_trip_preserves_fields(tmp_path):
    path = tmp_path / "memory.json"
    clock = FakeClock()
    store = EpisodicMemoryStore(path, clock=clock)
    store.add("persisted note", tags=["x"], metadata={"source": "test"}, record_id="r1")
    assert path.exists()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["version"] == FORMAT_VERSION

    reloaded = EpisodicMemoryStore(path, clock=clock)
    record = reloaded.get("r1")
    assert record.text == "persisted note"
    assert record.metadata == {"source": "test"}
    assert record.tags == ("x",)
    assert reloaded.path == path


def test_expired_records_are_dropped_when_loading(tmp_path):
    path = tmp_path / "memory.json"
    clock = FakeClock(0.0)
    EpisodicMemoryStore(path, clock=clock).add("brief", ttl=5)
    EpisodicMemoryStore(path, clock=clock).add("lasting", ttl=500)
    clock.now = 50.0
    reloaded = EpisodicMemoryStore(path, clock=clock)
    assert [record.text for record in reloaded.list()] == ["lasting"]


def test_autosave_disabled_defers_writing_until_save(tmp_path):
    path = tmp_path / "memory.json"
    store = EpisodicMemoryStore(path, autosave=False)
    store.add("pending")
    assert not path.exists()
    store.save()
    assert path.exists()
    with pytest.raises(MemoryStoreError):
        EpisodicMemoryStore().save()


@pytest.mark.parametrize(
    "content, message",
    [
        ("{not json", "cannot read memory file"),
        ('{"version": 99, "records": []}', "unsupported memory file format"),
        (f'{{"version": {FORMAT_VERSION}, "records": "nope"}}', "must be a list"),
        (f'{{"version": {FORMAT_VERSION}, "records": [42]}}', "records[0] must be an object"),
        (f'{{"version": {FORMAT_VERSION}, "records": [{{"id": "a"}}]}}', "records[0] is malformed"),
        (
            f'{{"version": {FORMAT_VERSION}, "records": [{{"id": "a", "text": 3, "created_at": 1}}]}}',
            "must be non-empty strings",
        ),
    ],
)
def test_corrupt_files_raise_memory_store_error(tmp_path, content, message):
    path = tmp_path / "memory.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(MemoryStoreError, match=re.escape(message)):
        EpisodicMemoryStore(path)


def test_failed_save_leaves_previous_file_intact_and_no_temp_files(tmp_path, monkeypatch):
    path = tmp_path / "memory.json"
    store = EpisodicMemoryStore(path)
    store.add("original", record_id="keep")
    before = path.read_text(encoding="utf-8")

    def broken_replace(src, dst):
        raise OSError("disk unplugged")

    monkeypatch.setattr(os, "replace", broken_replace)
    with pytest.raises(OSError):
        store.add("never persisted", record_id="lost")
    monkeypatch.undo()

    assert path.read_text(encoding="utf-8") == before
    assert sorted(item.name for item in tmp_path.iterdir()) == ["memory.json"]


# ---------------------------------------------------------------- working memory


def test_estimate_tokens_has_fixed_overhead_and_rejects_non_strings():
    assert estimate_tokens("") == 4
    assert estimate_tokens("abcd") == 5
    assert estimate_tokens("abcde") == 6
    with pytest.raises(TypeError):
        estimate_tokens(3)  # type: ignore[arg-type]


def test_eviction_drops_oldest_turns_and_keeps_system_prompt_pinned():
    evicted: list[str] = []
    buffer = WorkingMemory(40, "You are helpful.", on_evict=lambda turn: evicted.append(turn.content))
    for index in range(10):
        role = "user" if index % 2 == 0 else "assistant"
        buffer.add(role, f"message number {index} " * 2)
    assert buffer.system_prompt == "You are helpful."
    assert buffer.token_count <= 40
    assert buffer.evicted_count == len(evicted) > 0
    numbers = [int(turn.content.split()[2]) for turn in buffer.turns]
    assert numbers == list(range(numbers[0], 10))
    assert evicted[0].startswith("message number 0")


def test_add_returns_evicted_turns_in_order():
    buffer = WorkingMemory(25)
    buffer.add("user", "a" * 40)
    evicted = buffer.add("assistant", "b" * 40)
    assert [turn.role for turn in evicted] == ["user"]
    assert len(buffer) == 1


def test_oversized_message_is_refused_and_buffer_is_unchanged():
    buffer = WorkingMemory(20)
    buffer.add("user", "short")
    before = buffer.snapshot()
    with pytest.raises(ContextOverflowError):
        buffer.add("user", "x" * 200)
    assert buffer.snapshot() == before


def test_system_prompt_must_fit_with_the_newest_turn():
    buffer = WorkingMemory(10)
    with pytest.raises(ContextOverflowError):
        buffer.set_system("x" * 100)
    assert buffer.system_prompt is None


def test_set_system_evicts_turns_and_clearing_it_restores_space():
    buffer = WorkingMemory(40)
    for index in range(3):
        buffer.add("user", f"turn {index} " + "w" * 12)
    evicted = buffer.set_system("Follow the style guide closely and cite sources always.")
    assert buffer.token_count <= 40
    assert evicted
    assert buffer.set_system(None) == []
    assert buffer.system_prompt is None


def test_messages_start_with_user_turn_and_chat_format_is_plain_dicts():
    buffer = WorkingMemory(200)
    buffer.add("assistant", "earlier reply")
    buffer.add("user", "hello")
    buffer.add("tool", "result")
    assert buffer.messages() == [
        {"role": "user", "content": "hello"},
        {"role": "tool", "content": "result"},
    ]


def test_role_and_content_validation():
    buffer = WorkingMemory(100)
    with pytest.raises(ValueError, match="set_system"):
        buffer.add("system", "no")
    with pytest.raises(ValueError):
        buffer.add("robot", "beep")
    with pytest.raises(TypeError):
        buffer.add("user", 5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        WorkingMemory(0)
    with pytest.raises(TypeError):
        WorkingMemory(10, on_evict="print")  # type: ignore[arg-type]


def test_clear_keeps_system_prompt_and_does_not_count_as_eviction():
    buffer = WorkingMemory(100, "system text")
    buffer.add("user", "one")
    buffer.add("assistant", "two")
    buffer.clear()
    assert len(buffer) == 0
    assert buffer.system_prompt == "system text"
    assert buffer.evicted_count == 0
    assert buffer.token_count == estimate_tokens("system text")


# ---------------------------------------------------------------- summarizer


def test_split_sentences_handles_punctuation_and_line_breaks():
    text = "First point here. Second point!\nThird line?  Fourth"
    assert ExtractiveSummarizer.split_sentences(text) == [
        "First point here.",
        "Second point!",
        "Third line?",
        "Fourth",
    ]
    assert ExtractiveSummarizer.split_sentences("   \n  ") == []
    with pytest.raises(TypeError):
        ExtractiveSummarizer.split_sentences(None)  # type: ignore[arg-type]


def test_summary_keeps_most_salient_sentences_in_original_order():
    text = (
        "Solar panels convert sunlight into electricity. "
        "The weather was pleasant on Tuesday. "
        "Solar panel efficiency improved sharply, so solar power costs fell. "
        "Lunch was a sandwich."
    )
    summary = ExtractiveSummarizer().summarize(text, max_sentences=2)
    assert len(summary.sentences) == 2
    assert list(summary.indices) == sorted(summary.indices)
    assert summary.indices == (0, 2)
    assert all("solar" in sentence.lower() for sentence in summary.sentences)
    assert len(summary.scores) == 2


def test_duplicate_sentences_are_only_returned_once():
    text = "Alpha beta gamma delta. alpha  beta gamma delta. Epsilon zeta eta theta."
    summary = ExtractiveSummarizer().summarize(text, max_sentences=5)
    assert len(summary.sentences) == 2


def test_short_sentences_are_demoted_so_content_wins():
    text = "Hi. Ok. Data pipelines transform raw data into clean datasets."
    summary = ExtractiveSummarizer().summarize(text, max_sentences=1)
    assert summary.sentences == ("Data pipelines transform raw data into clean datasets.",)


def test_render_styles_and_summary_edge_cases():
    summarizer = ExtractiveSummarizer()
    summary = summarizer.summarize("Graphs model networks. Trees model hierarchies.", max_sentences=2)
    assert summary.render("bullets").splitlines() == [
        "- Graphs model networks.",
        "- Trees model hierarchies.",
    ]
    assert summary.render() == "Graphs model networks. Trees model hierarchies."
    with pytest.raises(ValueError):
        summary.render("pdf")
    empty = summarizer.summarize("   ")
    assert empty.sentences == () and empty.render() == ""
    with pytest.raises(ValueError):
        summarizer.summarize("x y z", max_sentences=0)


def test_summarizer_constructor_validation():
    with pytest.raises(ValueError):
        ExtractiveSummarizer(position_weight=-1)
    with pytest.raises(ValueError):
        ExtractiveSummarizer(min_tokens=0)
    with pytest.raises(ValueError):
        ExtractiveSummarizer(position_weight=float("nan"))
