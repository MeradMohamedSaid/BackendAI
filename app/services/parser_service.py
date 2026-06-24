import json
import re
from functools import lru_cache
from pathlib import Path

import spacy
from spacy.matcher import PhraseMatcher


SKILL_DATABASE_PATH = Path(__file__).resolve().parents[2] / "skill_db_relax_20.json"


@lru_cache
def get_parser_resources():
    nlp = spacy.load("en_core_web_sm")
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
    skill_names: dict[int, str] = {}

    with SKILL_DATABASE_PATH.open(encoding="utf-8") as handle:
        database = json.load(handle)

    for index, skill in enumerate(database.values()):
        canonical_name = skill.get("skill_name", "").strip()
        surface_forms = {
            canonical_name,
            skill.get("high_surfce_forms", {}).get("full", ""),
            *skill.get("low_surface_forms", []),
        }
        patterns = [
            nlp.make_doc(surface.strip())
            for surface in surface_forms
            if surface and surface.strip()
        ]
        if not patterns:
            continue

        matcher_key = f"SKILL_{index}"
        matcher.add(matcher_key, patterns)
        skill_names[nlp.vocab.strings[matcher_key]] = canonical_name

    return nlp, matcher, skill_names


def extract_email(text: str):
    match = re.search(r"[\w.-]+@[\w.-]+\.\w+", text)
    return match.group(0) if match else None


def extract_phone(text: str):
    match = re.search(r"(\+?\d[\d\-\s()]{7,}\d)", text)
    return match.group(0) if match else None


def extract_name(raw_text: str):
    nlp, _, _ = get_parser_resources()
    lines = raw_text.split("\n")[:5]

    for line in lines:
        line = line.strip()
        if not line:
            continue
        if "@" in line or any(char.isdigit() for char in line):
            continue

        normalized = re.sub(r"[|/_,:;-]+", " ", line)
        words = normalized.split()
        if 1 < len(words) <= 4:
            alpha_words = [word for word in words if word.isalpha()]
            if alpha_words and all(word[0].isupper() for word in alpha_words):
                return line

    doc = nlp(raw_text[:800])
    for entity in doc.ents:
        if entity.label_ == "PERSON" and 1 < len(entity.text.split()) <= 4:
            return entity.text
    return None


def extract_skills(text: str):
    nlp, matcher, skill_names = get_parser_resources()
    doc = nlp.make_doc(text)
    matches = matcher(doc)
    skills = {
        skill_names[match_id]
        for match_id, _, _ in matches
        if match_id in skill_names and skill_names[match_id]
    }
    return sorted(skills, key=str.casefold)


def parse_resume(raw_text: str, clean_text: str):
    return {
        "name": extract_name(raw_text),
        "email": extract_email(clean_text),
        "phone": extract_phone(clean_text),
        "skills": extract_skills(clean_text),
    }
