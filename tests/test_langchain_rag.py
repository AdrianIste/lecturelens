from lecturelens.langchain_rag import chunk_to_document, document_to_passage


def test_a_chunk_survives_the_round_trip_through_a_langchain_document():
    chunk = {"lecture": 6, "start": 4109.0, "end": 4170.0, "text": "collusion"}

    document = chunk_to_document(chunk)

    assert document.page_content == "collusion"
    assert document_to_passage(document) == chunk
