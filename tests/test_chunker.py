from chunker import chunk_documents, make_slug, split_into_chunks

LONG_TEXT = " ".join(f"Sentence number {i} is about leave policy." for i in range(200))


def test_short_text_stays_in_one_chunk():
    assert split_into_chunks("Short text.", max_chars=100) == ["Short text."]


def test_empty_text_gives_no_chunks():
    assert split_into_chunks("   ") == []


def test_long_text_is_split_and_no_chunk_is_too_long():
    chunks = split_into_chunks(LONG_TEXT, max_chars=500, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 500 for c in chunks)


def test_neighbouring_chunks_overlap():
    chunks = split_into_chunks(LONG_TEXT, max_chars=500, overlap=100)
    tail_words = chunks[0].split()[-3:]          # the last words of chunk 0 ...
    assert all(word in chunks[1] for word in tail_words)   # ... are repeated in chunk 1


def test_make_slug():
    assert make_slug("Annual Leave Policy!") == "annual-leave-policy"


def test_chunk_ids_are_stable_and_unique():
    docs = [{"source": "ABC Policy.pdf", "page": 1, "heading": "Annual Leave", "text": LONG_TEXT}]
    first = chunk_documents(docs, max_chars=500, overlap=50)
    second = chunk_documents(docs, max_chars=500, overlap=50)
    ids = [c["id"] for c in first]
    assert ids == [c["id"] for c in second]       # same input, same ids (safe to re-ingest)
    assert len(ids) == len(set(ids))              # no two chunks share an id


def test_heading_is_added_to_the_start_of_each_chunk():
    docs = [{"source": "p.pdf", "page": 1, "heading": "Dental", "text": "Up to RM300 per year."}]
    assert chunk_documents(docs)[0]["text"] == "Dental: Up to RM300 per year."