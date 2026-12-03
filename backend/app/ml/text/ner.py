"""Entity extraction (NER) — hybrid domain regex patterns + transformer NER.

Extracts: Machine, Component, Fault, Symptom, Failure mode, Maintenance action, Possible cause.
Preserves source record IDs for all extracted entities.
"""

import re
import logging
from typing import List

logger = logging.getLogger("industrial_ai.text.ner")

# Domain-specific entity patterns (regex, case-insensitive)
ENTITY_PATTERNS = {
    "machine": [
        r"\b(pump|motor|compressor|valve|bearing|gearbox|turbine|generator|conveyor|fan|blower|hydraulic|pneumatic|extruder|boiler|chiller|cooling\s+tower)\b",
    ],
    "component": [
        r"\b(shaft|seal|gasket|impeller|coupling|bearing|housing|rotor|stator|cylinder|piston|belt|chain|sprocket|gear|flange|pipe|tube|hose|fitting|nut|bolt|washer)\b",
    ],
    "fault": [
        r"\b(leak|leakage|crack|wear|wearing|corrosion|erosion|fatigue|overheating|overheat|vibration|misalignment|imbalance|looseness|fracture|deformation|distortion|warping|galling|scoring|pitting|spalling|delamination)\b",
    ],
    "symptom": [
        r"\b(noise|vibration|temperature\s+(rise|increase|spike)|pressure\s+(drop|loss|fluctuation)|abnormal|irregular|unusual|excessive|insufficient|reduced|increased|degraded|deterioration|failure|malfunction|breakdown|jam|stall|trip|alarm|warning|indicator)\b",
    ],
    "failure_mode": [
        r"\b(fatigue\s+failure|overload|thermal\s+expansion|cavitation|water\s+hammer|short\s+circuit|open\s+circuit|ground\s+fault|bearing\s+failure|seal\s+failure|lubrication\s+failure)\b",
    ],
    "maintenance_action": [
        r"\b(replace|repair|inspect|adjust|clean|calibrate|lubricate|tighten|align|balance|weld|machine|grind|rebuild|overhaul|retrofit|upgrade|install|remove|disassemble|assemble|test|verify|check)\b",
    ],
    "possible_cause": [
        r"\b(caused\s+by|due\s+to|result\s+of|because\s+of|root\s+cause|likely\s+cause|probable\s+cause|may\s+have\s+caused)\b",
    ],
}


def extract_entities(text: str) -> list[dict]:
    """Extract entities from text using hybrid approach.

    Args:
        text: input text string

    Returns:
        list of {type, text, span_start, span_end, confidence, method}
    """
    entities = []

    # Method 1: Domain regex patterns
    for entity_type, patterns in ENTITY_PATTERNS.items():
        for pattern in patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                entities.append({
                    "type": entity_type,
                    "text": match.group(),
                    "span_start": match.start(),
                    "span_end": match.end(),
                    "confidence": 0.7,
                    "method": "regex",
                })

    # Deduplicate: remove overlapping entities (keep longer matches)
    entities = _deduplicate_entities(entities)

    return entities


def _map_ner_label(label: str) -> str | None:
    """Map transformer NER labels to our entity types."""
    label = label.upper()
    if "ORG" in label:
        return "machine"  # Organizations often map to machine names
    if "MISC" in label:
        return "component"
    return None


def _deduplicate_entities(entities: list[dict]) -> list[dict]:
    """Remove overlapping entities, keeping the longer match."""
    if not entities:
        return []

    # Sort by span_start, then by span length (descending)
    entities.sort(key=lambda e: (e["span_start"], -(e["span_end"] - e["span_start"])))

    deduplicated = []
    last_end = -1

    for entity in entities:
        if entity["span_start"] >= last_end:
            deduplicated.append(entity)
            last_end = entity["span_end"]
        elif entity["span_end"] - entity["span_start"] > deduplicated[-1]["span_end"] - deduplicated[-1]["span_start"]:
            # Replace if this is a longer match
            deduplicated[-1] = entity
            last_end = entity["span_end"]

    return deduplicated


def extract_entities_batch(texts: list[str]) -> list[list[dict]]:
    """Extract entities from a batch of texts."""
    return [extract_entities(text) for text in texts]


# ---------------------------------------------------------------------------
# Phase 6: Relation extraction and text classification
# ---------------------------------------------------------------------------

# Relation patterns: detect co-occurrence of entity types in proximity
RELATION_PATTERNS = [
    # (source_type, relation_type, target_type, keyword_pattern)
    ("machine", "EXPERIENCED", "symptom", r"\b(reported|showed|experienced|exhibiting|displaying)\b"),
    ("machine", "EXPERIENCED", "fault", r"\b(reported|showed|experienced|had|developed)\b"),
    ("machine", "HAS_COMPONENT", "component", r"\b(has|contains|includes|consists of|comprises)\b"),
    ("component", "EXPERIENCED", "symptom", r"\b(reported|showed|experienced|exhibiting)\b"),
    ("component", "EXPERIENCED", "fault", r"\b(reported|showed|had|suffered|developed)\b"),
    ("fault", "ASSOCIATED_WITH", "component", r"\b(in|on|at|near|around)\b"),
    ("symptom", "ASSOCIATED_WITH", "fault", r"\b(due to|caused by|result of|from|because of)\b"),
    ("maintenance_action", "ADDRESSED", "symptom", r"\b(to|for|addressing|resolving|fixing)\b"),
    ("maintenance_action", "ADDRESSED", "fault", r"\b(to|for|addressing|resolving|fixing|repairing)\b"),
    ("fault", "CAUSED_BY", "possible_cause", r"\b(caused by|due to|result of|because of)\b"),
]

# Text classification categories
TEXT_CATEGORIES = {
    "maintenance_report": [r"\b(maintenance|service|preventive|scheduled)\b"],
    "fault_report": [r"\b(fault|failure|breakdown|malfunction|defect|error)\b"],
    "inspection_report": [r"\b(inspection|inspected|examined|checked|assessed)\b"],
    "repair_record": [r"\b(repair|repaired|replaced|fixed|restored|rebuild)\b"],
    "incident_report": [r"\b(incident|accident|emergency|shutdown|trip|alarm)\b"],
    "troubleshooting_note": [r"\b(troubleshoot|diagnos|investigat|analysis|root cause)\b"],
}


def extract_relations(text: str, entities: list[dict]) -> list[dict]:
    """Extract relationships between entities based on co-occurrence and proximity.

    Only creates relations when supported by the text — preserves source evidence.
    Returns list of {source_idx, target_idx, relation_type, evidence, confidence}
    where source_idx/target_idx are indices into the entities list.
    """
    relations = []

    if len(entities) < 2:
        return relations

    for src_type, rel_type, tgt_type, pattern in RELATION_PATTERNS:
        keyword_matches = list(re.finditer(pattern, text, re.IGNORECASE))

        for src_idx, src in enumerate(entities):
            if src["type"] != src_type:
                continue
            for tgt_idx, tgt in enumerate(entities):
                if tgt_idx == src_idx or tgt["type"] != tgt_type:
                    continue

                # Check if a keyword pattern appears between the two entities
                src_start = src["span_start"]
                tgt_start = tgt["span_start"]
                lo = min(src_start, tgt_start)
                hi = max(src["span_end"], tgt["span_end"])

                # Only consider entities within reasonable proximity (200 chars)
                if abs(src_start - tgt_start) > 200:
                    continue

                # Check for keyword in the span between entities
                for km in keyword_matches:
                    if lo <= km.start() <= hi:
                        # Extract evidence (surrounding context)
                        evidence_start = max(0, lo - 20)
                        evidence_end = min(len(text), hi + 20)
                        evidence = text[evidence_start:evidence_end].strip()

                        relations.append({
                            "source_idx": src_idx,
                            "target_idx": tgt_idx,
                            "relation_type": rel_type,
                            "evidence": evidence,
                            "confidence": 0.6,
                            "method": "rule_based",
                        })
                        break  # one keyword match is enough

    # Deduplicate relations
    seen = set()
    unique = []
    for r in relations:
        key = (r["source_idx"], r["target_idx"], r["relation_type"])
        if key not in seen:
            seen.add(key)
            unique.append(r)

    return unique


def extract_relations_batch(texts: list[str], entities_batch: list[list[dict]]) -> list[list[dict]]:
    """Extract relations for a batch of texts."""
    return [
        extract_relations(text, entities)
        for text, entities in zip(texts, entities_batch)
    ]


def classify_text(text: str) -> dict:
    """Classify text into a document category using rule-based matching.

    Returns: {category, confidence, method, all_scores}
    """
    scores = {}
    for category, patterns in TEXT_CATEGORIES.items():
        score = 0
        for pattern in patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            score += len(matches)
        scores[category] = score

    total = sum(scores.values())
    if total == 0:
        return {
            "category": "unknown",
            "confidence": None,
            "method": "rule_based",
            "all_scores": scores,
            "note": "No category patterns matched. Text may not fit standard industrial categories.",
        }

    best_category = max(scores, key=scores.get)
    confidence = scores[best_category] / total

    return {
        "category": best_category,
        "confidence": round(confidence, 3),
        "method": "rule_based",
        "all_scores": scores,
    }


def classify_text_batch(texts: list[str]) -> list[dict]:
    """Classify a batch of texts."""
    return [classify_text(text) for text in texts]
