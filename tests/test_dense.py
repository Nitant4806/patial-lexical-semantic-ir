import numpy as np

from src.dense_retriever import DenseRetriever, TfidfSvdBackend


def _poi(pid, title, description=""):
    return {
        "poi_id": pid,
        "title": title,
        "description": description,
        "text": f"{title}. {description}".strip(),
    }


def test_tfidf_svd_fallback_retrieves_related_text(tmp_path):
    pois = [
        _poi("1", "Museo del Prado", "Museo de arte clásico en Madrid"),
        _poi("2", "Parque del Retiro", "Parque público con jardines"),
        _poi("3", "Estadio Santiago Bernabéu", "Estadio de fútbol"),
    ]
    backend = TfidfSvdBackend(n_components=8)
    retriever = DenseRetriever(pois, backend=backend, cache_dir=tmp_path, corpus_tag="test")
    assert retriever.embeddings.shape[0] == 3
    ranked = retriever.search("museo de arte")
    assert ranked[0] == "1"


def test_dense_cache_is_reused(tmp_path):
    pois = [_poi("1", "Museo del Prado"), _poi("2", "Parque del Retiro")]
    backend = TfidfSvdBackend(n_components=4)
    first = DenseRetriever(pois, backend=backend, cache_dir=tmp_path, corpus_tag="cache")
    assert first.cache_hit is False
    second = DenseRetriever(
        pois, backend=TfidfSvdBackend(n_components=4), cache_dir=tmp_path, corpus_tag="cache"
    )
    assert second.cache_hit is True
    assert np.allclose(first.embeddings, second.embeddings)
