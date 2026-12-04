from src.bm25_retriever import BM25Retriever, strip_accents, tokenize


def _poi(pid, title, description=""):
    return {
        "poi_id": pid,
        "title": title,
        "description": description,
        "text": f"{title}. {description}".strip(),
    }


def test_tokenize_is_accent_insensitive_and_drops_stopwords():
    assert strip_accents("Bernabéu") == "Bernabeu"
    tokens = tokenize("El Museo del Prado y el Parque del Retiro")
    assert "museo" in tokens and "prado" in tokens and "parque" in tokens
    assert "el" not in tokens and "del" not in tokens


def test_bm25_ranks_exact_name_first():
    pois = [
        _poi("1", "Museo del Prado", "Museo de arte en Madrid"),
        _poi("2", "Parque del Retiro", "Parque público de Madrid"),
        _poi("3", "Museo Reina Sofía", "Museo de arte moderno"),
    ]
    retriever = BM25Retriever(pois)
    assert retriever.search("Museo del Prado")[0] == "1"


def test_bm25_empty_corpus():
    retriever = BM25Retriever([])
    assert retriever.search("anything") == []
