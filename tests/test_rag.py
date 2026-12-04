from src.rag import RAGGenerator, build_context, check_faithfulness


POIS = [
    {
        "poi_id": "1",
        "title": "Museo del Prado",
        "description": "Museo de arte en Madrid.",
        "relevance": 1,
        "price": "15€",
        "occupancy": 870,
        "capacity": 1171,
        "distance_km": 1.1,
    },
    {
        "poi_id": "2",
        "title": "Parque del Retiro",
        "description": "Parque público.",
        "relevance": 1,
        "price": "0€",
        "occupancy": 100,
        "capacity": 500,
        "distance_km": 2.0,
    },
]


def test_build_context_contains_titles():
    context = build_context(POIS)
    assert "Museo del Prado" in context
    assert "Parque del Retiro" in context


def test_extractive_fallback_is_faithful():
    generator = RAGGenerator(provider=None, provider_name="extractive")
    result = generator.generate("museos", POIS)
    assert result["used_fallback"] is True
    check = check_faithfulness(
        result["answer"],
        POIS,
        all_titles=[p["title"] for p in POIS] + ["Museo Reina Sofía"],
    )
    assert check["faithful"] is True
    assert check["n_hallucinated"] == 0


def test_faithfulness_detects_unretrieved_title():
    answer = "You should visit the Museo del Prado and the Museo Reina Sofía."
    check = check_faithfulness(
        answer,
        POIS,
        all_titles=[p["title"] for p in POIS] + ["Museo Reina Sofía"],
    )
    assert check["faithful"] is False
    assert "Museo Reina Sofía" in check["hallucinated_titles"]
