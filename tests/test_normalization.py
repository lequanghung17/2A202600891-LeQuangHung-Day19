from src.normalization import deduplicate_triples, normalize_entity, normalize_relation


def test_normalize_entity_alias():
    assert normalize_entity(" Tesla Inc. ") == "Tesla"
    assert normalize_entity("byd company") == "BYD"


def test_normalize_relation():
    assert normalize_relation(" reports revenue ") == "REPORTS_REVENUE"


def test_deduplicate_triples_merges_sources():
    triples = [
        {
            "subject": "Tesla Inc.",
            "subject_type": "Company",
            "relation": "competes with",
            "object": "BYD Company",
            "object_type": "Company",
            "source_id": "doc_a",
        },
        {
            "subject": "Tesla",
            "subject_type": "Company",
            "relation": "COMPETES_WITH",
            "object": "BYD",
            "object_type": "Company",
            "source_id": "doc_b",
        },
    ]
    deduped = deduplicate_triples(triples)
    assert len(deduped) == 1
    assert deduped[0]["subject"] == "Tesla"
    assert deduped[0]["object"] == "BYD"
    assert deduped[0]["source_ids"] == ["doc_a", "doc_b"]
