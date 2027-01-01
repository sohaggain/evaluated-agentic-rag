import threading

import pytest

from agentic_rag.search import merge
from agentic_rag.store import Store, WrongModel

from .conftest import DATABASE_URL, WordEmbedder


def texts(hits):
    return [h.passage.text for h in hits]


def test_merge_rewards_what_both_searches_found():
    assert [i for i, _ in merge([1, 2, 3], [3, 4])] == [3, 1, 2, 4]


@pytest.mark.parametrize("method", ["vector", "keyword", "hybrid", "rerank"])
def test_every_method_finds_the_passage(library, method):
    library.add("public", "a", "Prices", "A cargo bike costs 55 euros.")
    library.add("public", "b", "Hours", "The shop opens at nine.")
    assert texts(library.search("How much is a cargo bike?", 1, None, method)) == ["A cargo bike costs 55 euros."]


def test_bm25_prefers_rare_words_over_repeated_common_ones(library):
    for i in range(10):
        library.add("public", f"c{i}", "x", "shop shop shop shop opens early")
    library.add("public", "rare", "x", "The shop sells a velomobile once in a while and only when asked nicely")
    assert library.search("shop velomobile", 1, None, "keyword")[0].passage.source == "rare"


def test_adding_again_changes_nothing_and_a_new_version_replaces_the_old(library):
    assert library.add("public", "a", "Prices", "A bike costs 5 euros.") == 1
    assert library.add("public", "a", "Prices", "A bike costs 5 euros.") == 0
    assert library.add("public", "a", "Prices", "A bike costs 9 euros.") == 1
    for method in ("vector", "keyword"):
        assert texts(library.search("bike costs", 5, None, method)) == ["A bike costs 9 euros."]


def test_two_writers_of_one_document_leave_one_version(library):
    def write(n):
        library.add("public", "a", "t", f"Version {n} of the text.")

    threads = [threading.Thread(target=write, args=(n,)) for n in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(library.search("version text", 10)) == 1


@pytest.mark.parametrize("method", ["vector", "keyword", "hybrid", "rerank"])
def test_a_search_stays_inside_its_collections(library, method):
    for i in range(30):
        library.add("secret", f"s{i}", "Salary", f"The salary of person {i} is high.")
    library.add("public", "p", "Jobs", "The salary is in the contract.")
    assert texts(library.search("salary", 10, ["public"], method)) == ["The salary is in the contract."]
    assert library.search("salary", 10, [], method) == []


def test_a_deleted_document_is_gone_from_both_indexes(library):
    library.add("public", "a", "t", "Something to forget.")
    assert library.store.delete(library.store.documents(None)[0]["id"])
    assert library.search("something to forget", 5) == []
    assert not library.store.delete(1)


@pytest.mark.parametrize("query", ["", "the of and", "'; DROP TABLE chunks; --", "a & b | !c", "বাংলা প্রশ্ন"])
def test_odd_questions_do_not_break_the_search(library, query):
    library.add("public", "a", "t", "Some text.")
    library.search(query or "?", 5)
    assert len(library.store.documents(None)) == 1


def test_vectors_of_another_model_are_refused(library):
    other = WordEmbedder()
    other.name = "another"
    with pytest.raises(WrongModel):
        Store(DATABASE_URL).open(other)
