from __future__ import annotations

import re
from collections import OrderedDict

from src.config import load_settings
from src.utils import read_json, write_json


ALIASES = {
    "tesla inc": "Tesla",
    "tesla": "Tesla",
    "byd": "BYD",
    "byd company": "BYD",
    "polestar automotive holding uk plc": "Polestar",
    "polestar": "Polestar",
    "vinfast auto ltd": "VinFast",
    "vinfast": "VinFast",
    "zeekr intelligent technology holding limited": "ZEEKR",
    "zeekr intelligent technology": "ZEEKR",
    "zeekr": "ZEEKR",
    "nikola corporation": "Nikola",
    "nikola": "Nikola",
    "mercedes-benz group ag": "Mercedes-Benz",
    "mercedes-benz group": "Mercedes-Benz",
    "mercedes benz": "Mercedes-Benz",
    "hyundai-kia": "Hyundai-Kia",
    "hyundai kia": "Hyundai-Kia",
    "general motors": "GM",
    "volkswagen": "Volkswagen",
    "stellantis": "Stellantis",
    "bmw": "BMW",
    "jolt energy": "Jolt Energy",
    "numbat": "Numbat",
    "charge zone": "Charge Zone",
    "u.s.": "United States",
    "us": "United States",
    "united states": "United States",
    "viet nam": "Vietnam",
}

ENTITY_TYPES = {
    "Company",
    "Person",
    "Product",
    "Technology",
    "Platform",
    "Market",
    "Country",
    "City",
    "Policy",
    "Metric",
    "Year",
    "Organization",
    "Sector",
    "Other",
}


def normalize_entity(value: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(value)).strip(" \t\r\n\"'“”‘’.,;:()[]{}")
    alias_key = cleaned.casefold()
    if alias_key in ALIASES:
        return ALIASES[alias_key]
    return cleaned


def normalize_relation(value: str) -> str:
    relation = str(value).strip().upper()
    relation = re.sub(r"[\s\-]+", "_", relation)
    relation = re.sub(r"[^A-Z0-9_]", "", relation)
    relation = re.sub(r"_+", "_", relation).strip("_")
    return relation or "RELATED_TO"


def normalize_entity_type(value: str) -> str:
    cleaned = re.sub(r"\s+", " ", str(value)).strip().title()
    return cleaned if cleaned in ENTITY_TYPES else "Other"


def normalize_triple(triple: dict) -> dict:
    source_ids = triple.get("source_ids")
    if source_ids is None:
        source_id = triple.get("source_id")
        source_ids = [source_id] if source_id else []
    chunk_ids = triple.get("chunk_ids")
    if chunk_ids is None:
        chunk_id = triple.get("chunk_id")
        chunk_ids = [chunk_id] if chunk_id else []

    return {
        "subject": normalize_entity(triple.get("subject", "")),
        "subject_type": normalize_entity_type(triple.get("subject_type", "Other")),
        "relation": normalize_relation(triple.get("relation", "RELATED_TO")),
        "object": normalize_entity(triple.get("object", "")),
        "object_type": normalize_entity_type(triple.get("object_type", "Other")),
        "source_ids": sorted({str(item) for item in source_ids if item}),
        "chunk_ids": sorted({str(item) for item in chunk_ids if item}),
    }


def deduplicate_triples(triples: list[dict]) -> list[dict]:
    deduped: OrderedDict[tuple[str, str, str], dict] = OrderedDict()
    for triple in triples:
        item = normalize_triple(triple)
        if not item["subject"] or not item["object"]:
            continue
        key = (item["subject"].casefold(), item["relation"], item["object"].casefold())
        if key not in deduped:
            deduped[key] = item
            continue
        existing = deduped[key]
        existing["source_ids"] = sorted(set(existing["source_ids"]) | set(item["source_ids"]))
        existing["chunk_ids"] = sorted(set(existing["chunk_ids"]) | set(item["chunk_ids"]))
        if existing["subject_type"] == "Other" and item["subject_type"] != "Other":
            existing["subject_type"] = item["subject_type"]
        if existing["object_type"] == "Other" and item["object_type"] != "Other":
            existing["object_type"] = item["object_type"]

    return sorted(deduped.values(), key=lambda row: (row["subject"].casefold(), row["relation"], row["object"].casefold()))


def normalize_triples_file(force_rebuild: bool = True) -> list[dict]:
    settings = load_settings()
    input_path = settings.output_dir / "raw_triples.json"
    output_path = settings.output_dir / "normalized_triples.json"
    if output_path.exists() and not force_rebuild:
        return read_json(output_path)
    triples = read_json(input_path)
    normalized = deduplicate_triples(triples)
    write_json(output_path, normalized)
    return normalized


if __name__ == "__main__":
    normalized_ = normalize_triples_file(force_rebuild=True)
    print(f"normalized_triples={len(normalized_)}")
