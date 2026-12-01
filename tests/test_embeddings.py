from lecturelens.embeddings import BGE_INSTRUCTION, query_instruction


def test_english_bge_models_use_the_query_instruction():
    assert query_instruction("BAAI/bge-small-en-v1.5") == BGE_INSTRUCTION
    assert query_instruction("BAAI/bge-base-en-v1.5") == BGE_INSTRUCTION


def test_models_without_an_instruction_get_an_empty_one():
    assert query_instruction("BAAI/bge-m3") == ""
