import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import spacy

from app.services.transformer_resume_ner import TransformerResumeNER

logger = logging.getLogger(__name__)


CV_ENTITY_FIELDS = (
    "Name",
    "Skills",
    "Designation",
    "Degree",
    "College Name",
    "Companies worked at",
    "Location",
    "Years of Experience",
    "Graduation Year",
)

JOB_ENTITY_FIELDS = (
    "Name",
    "Skills",
    "Designation",
    "Location",
    "Years of Experience",
)


class RecruitmentService:
    def __init__(self, model_dir: Path, resume_ner_model_dir: Path | None = None) -> None:
        self.model_dir = model_dir
        self.resume_ner_model_dir = resume_ner_model_dir
        self.nlp = None
        self.resume_ner: TransformerResumeNER | None = None
        self.ner_load_error: str | None = None
        self.job_vectors: np.ndarray | None = None
        self.candidate_vectors: np.ndarray | None = None
        self.job_records: list[dict[str, Any]] = []
        self.candidate_records: list[dict[str, Any]] = []
        self.job_id_to_index: dict[str, int] = {}
        self.resume_id_to_index: dict[str, int] = {}

    @property
    def loaded(self) -> bool:
        return (
            (self.resume_ner is not None or self.nlp is not None)
            and self.job_vectors is not None
            and self.candidate_vectors is not None
        )

    def load(self) -> None:
        required_paths = {
            "spaCy NER fallback": self.model_dir / "hybrid_resume_ner_regex_fixed",
            "job vectors": self.model_dir / "job_vectors.npy",
            "candidate vectors": self.model_dir / "candidate_profile_vectors.npy",
            "job records": self.model_dir / "job_records.json",
            "candidate records": self.model_dir / "candidate_profile_records.json",
        }
        missing = [label for label, path in required_paths.items() if not path.exists()]
        if missing:
            raise FileNotFoundError(
                f"Missing recruitment artifacts in {self.model_dir}: {', '.join(missing)}"
            )

        if self.resume_ner_model_dir is not None and self.resume_ner_model_dir.exists():
            self.resume_ner = TransformerResumeNER(self.resume_ner_model_dir)
            try:
                self.resume_ner.load()
            except (ImportError, ModuleNotFoundError, OSError, RuntimeError) as exc:
                self.ner_load_error = str(exc)
                self.resume_ner = None
                logger.warning(
                    "Falling back to spaCy resume NER because transformer NER "
                    "could not be loaded from %s: %s",
                    self.resume_ner_model_dir,
                    exc,
                )

        if self.resume_ner is None:
            self.nlp = spacy.load(required_paths["spaCy NER fallback"])

        self.job_vectors = np.load(required_paths["job vectors"])
        self.candidate_vectors = np.load(required_paths["candidate vectors"])

        with required_paths["job records"].open(encoding="utf-8") as handle:
            self.job_records = json.load(handle)
        with required_paths["candidate records"].open(encoding="utf-8") as handle:
            self.candidate_records = json.load(handle)

        self._validate()
        self.job_id_to_index = {
            str(record["job_id"]): index
            for index, record in enumerate(self.job_records)
        }
        self.resume_id_to_index = {
            str(record["resume_id"]): index
            for index, record in enumerate(self.candidate_records)
        }

    def metadata(self) -> dict[str, Any]:
        self._ensure_loaded()
        return {
            "model_dir": str(self.model_dir),
            "resume_ner_model_dir": (
                str(self.resume_ner_model_dir) if self.resume_ner_model_dir else None
            ),
            "ner_engine": "transformers" if self.resume_ner else "spacy",
            "ner_load_error": self.ner_load_error,
            "pipeline": (
                ["transformer-token-classification"]
                if self.resume_ner
                else list(self.nlp.pipe_names)
            ),
            "labels": self._labels(),
            "jobs": len(self.job_records),
            "candidates": len(self.candidate_records),
            "job_vector_shape": list(self.job_vectors.shape),
            "candidate_vector_shape": list(self.candidate_vectors.shape),
        }

    def extract_entities(self, text: str) -> dict[str, list[str]]:
        self._ensure_loaded()
        if self.resume_ner is not None:
            return self.resume_ner.extract_entities(text)

        doc = self.nlp(text)
        entities: dict[str, list[str]] = {}
        for entity in doc.ents:
            values = entities.setdefault(entity.label_, [])
            value = entity.text.strip()
            if value and value not in values:
                values.append(value)
        return entities

    def extract_cv(self, text: str) -> dict[str, Any]:
        entities = filter_entities(self.extract_entities(text), CV_ENTITY_FIELDS)
        merge_candidate_entities(entities, infer_candidate_entities(text))
        return {
            "entities": entities,
            "candidate_profile": build_profile_text(
                entities,
                (
                    "Skills",
                    "Designation",
                    "Degree",
                    "College Name",
                    "Companies worked at",
                    "Location",
                    "Years of Experience",
                ),
            ),
        }

    def parse_resume_summary(self, raw_text: str, clean_text: str) -> dict[str, Any]:
        structured_cv = self.extract_cv(raw_text)
        entities = structured_cv["entities"]
        email_values = entities.get("Email Address", [])
        model_name = first_value(entities.get("Name"))
        inferred_name = infer_name(raw_text)
        return {
            "name": best_resume_name(model_name, inferred_name),
            "email": first_value(email_values) or extract_email(clean_text),
            "phone": extract_phone(clean_text),
            "skills": entities.get("Skills", []),
        }

    def extract_job(self, text: str) -> dict[str, Any]:
        entities = filter_entities(self.extract_entities(text), JOB_ENTITY_FIELDS)
        merge_entities(entities, infer_job_entities(text))
        return {
            "entities": entities,
            "job_profile": build_profile_text(
                entities,
                ("Skills", "Designation", "Location", "Years of Experience"),
            ),
        }

    def get_candidate_vector(
        self,
        resume_id: str | None = None,
        candidate_index: int | None = None,
    ) -> tuple[int, dict[str, Any], list[float]]:
        self._ensure_loaded()
        index = self.resolve_candidate_index(resume_id, candidate_index)
        return index, self.candidate_records[index], self.candidate_vectors[index].tolist()

    def get_job_vector(
        self,
        job_id: str | None = None,
        job_index: int | None = None,
    ) -> tuple[int, dict[str, Any], list[float]]:
        self._ensure_loaded()
        index = self.resolve_job_index(job_id, job_index)
        return index, self.job_records[index], self.job_vectors[index].tolist()

    def resolve_candidate_index(
        self,
        resume_id: str | None = None,
        candidate_index: int | None = None,
    ) -> int:
        self._ensure_loaded()
        if resume_id is not None:
            index = self.resume_id_to_index.get(str(resume_id))
            if index is None:
                raise KeyError("resume_id was not found")
            return index
        if candidate_index is not None:
            self._validate_index(
                candidate_index,
                len(self.candidate_records),
                "candidate_index",
            )
            return candidate_index
        raise ValueError("resume_id or candidate_index is required")

    def resolve_job_index(
        self,
        job_id: str | None = None,
        job_index: int | None = None,
    ) -> int:
        self._ensure_loaded()
        if job_id is not None:
            index = self.job_id_to_index.get(str(job_id))
            if index is None:
                raise KeyError("job_id was not found")
            return index
        if job_index is not None:
            self._validate_index(job_index, len(self.job_records), "job_index")
            return job_index
        raise ValueError("job_id or job_index is required")

    def match_jobs_for_candidate(
        self,
        index: int,
        top_k: int,
    ) -> list[dict[str, Any]]:
        self._ensure_loaded()
        self._validate_index(index, len(self.candidate_records), "candidate_index")
        return self._top_matches(
            self.candidate_vectors[index],
            self.job_vectors,
            self.job_records,
            top_k,
        )

    def match_candidates_for_job(
        self,
        index: int,
        top_k: int,
    ) -> list[dict[str, Any]]:
        self._ensure_loaded()
        self._validate_index(index, len(self.job_records), "job_index")
        return self._top_matches(
            self.job_vectors[index],
            self.candidate_vectors,
            self.candidate_records,
            top_k,
        )

    def match_jobs_for_vector(
        self,
        vector: list[float],
        top_k: int,
    ) -> list[dict[str, Any]]:
        self._ensure_loaded()
        query = self._validated_vector(vector, "vector")
        return self._top_matches(query, self.job_vectors, self.job_records, top_k)

    def match_candidates_for_vector(
        self,
        vector: list[float],
        top_k: int,
    ) -> list[dict[str, Any]]:
        self._ensure_loaded()
        query = self._validated_vector(vector, "vector")
        return self._top_matches(
            query,
            self.candidate_vectors,
            self.candidate_records,
            top_k,
        )

    def score_vectors(
        self,
        cv_vector: list[float],
        job_vector: list[float],
    ) -> float:
        query = self._validated_vector(cv_vector, "cv_vector")
        target = self._validated_vector(job_vector, "job_vector")
        return float(cosine_similarity(query, target.reshape(1, -1))[0])

    def rank_vectors(
        self,
        cv_vector: list[float],
        job_vectors: list[list[float]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        self._ensure_loaded()
        query = self._validated_vector(cv_vector, "cv_vector")
        matrix = np.asarray(job_vectors, dtype=np.float32)
        expected_width = self.job_vectors.shape[1]
        if matrix.ndim != 2 or matrix.shape[1] != expected_width:
            raise ValueError(
                f"job_vectors must be a list of vectors with length {expected_width}"
            )
        if not np.isfinite(matrix).all():
            raise ValueError("job_vectors must only contain finite numbers")

        scores = cosine_similarity(query, matrix)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            {"score": float(scores[index]), "index": int(index)}
            for index in top_indices
        ]

    def evaluate_candidate(
        self,
        candidate_text: str,
        job_text: str,
        weights: dict[str, float],
    ) -> dict[str, Any]:
        structured_cv = self.extract_cv(candidate_text)
        structured_job = self.extract_job(job_text)
        enrich_entities_from_text(structured_cv["entities"], candidate_text)
        enrich_entities_from_text(structured_job["entities"], job_text)
        evaluation = score_structured_profiles(
            structured_cv["entities"],
            structured_job["entities"],
            weights,
        )
        return {
            **evaluation,
            "structured_cv": structured_cv,
            "structured_job": structured_job,
        }

    def _validated_vector(self, vector: list[float], field_name: str) -> np.ndarray:
        self._ensure_loaded()
        result = np.asarray(vector, dtype=np.float32)
        expected_width = self.job_vectors.shape[1]
        if result.shape != (expected_width,):
            raise ValueError(f"{field_name} must have length {expected_width}")
        if not np.isfinite(result).all():
            raise ValueError(f"{field_name} must only contain finite numbers")
        return result

    def _top_matches(
        self,
        query_vector: np.ndarray,
        matrix: np.ndarray,
        records: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        scores = cosine_similarity(query_vector, matrix)
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [
            {
                "score": float(scores[index]),
                "percentage": round(max(0.0, min(1.0, float(scores[index]))) * 100, 2),
                "index": int(index),
                "record": records[int(index)],
            }
            for index in top_indices
        ]

    def _validate(self) -> None:
        if self.job_vectors.ndim != 2 or self.candidate_vectors.ndim != 2:
            raise ValueError("job and candidate vectors must be two-dimensional")
        if len(self.job_records) != len(self.job_vectors):
            raise ValueError("job records and vectors are not aligned")
        if len(self.candidate_records) != len(self.candidate_vectors):
            raise ValueError("candidate records and vectors are not aligned")
        if self.job_vectors.shape[1] != self.candidate_vectors.shape[1]:
            raise ValueError("job and candidate vectors must have the same width")
        if not np.isfinite(self.job_vectors).all():
            raise ValueError("job vectors contain non-finite values")
        if not np.isfinite(self.candidate_vectors).all():
            raise ValueError("candidate vectors contain non-finite values")

    def _ensure_loaded(self) -> None:
        if not self.loaded:
            raise RuntimeError("recruitment models are not loaded")

    @staticmethod
    def _validate_index(index: int, length: int, field_name: str) -> None:
        if index < 0 or index >= length:
            raise IndexError(f"{field_name} must be between 0 and {length - 1}")

    def _labels(self) -> list[str]:
        if self.resume_ner is not None:
            return sorted(
                {label.split("-", 1)[-1] for label in self.resume_ner.labels}
                - {"O"}
            )
        if self.nlp is not None and "ner" in self.nlp.pipe_names:
            return sorted(self.nlp.get_pipe("ner").labels)
        return []


def cosine_similarity(query_vector: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    query = query_vector.astype(np.float32)
    matrix = matrix.astype(np.float32)
    query_norm = np.linalg.norm(query)
    matrix_norms = np.linalg.norm(matrix, axis=1)
    denominator = np.where(matrix_norms * query_norm == 0, 1e-12, matrix_norms * query_norm)
    return matrix @ query / denominator


def first_value(values: list[str] | None) -> str | None:
    if not values:
        return None
    return values[0]


def extract_email(text: str) -> str | None:
    match = re.search(r"[\w.-]+@[\w.-]+\.\w+", text)
    return match.group(0) if match else None


def extract_phone(text: str) -> str | None:
    match = re.search(r"(\+?\d[\d\-\s()]{7,}\d)", text)
    return match.group(0) if match else None


def infer_name(raw_text: str) -> str | None:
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
    return None


def best_resume_name(model_name: str | None, inferred_name: str | None) -> str | None:
    if not model_name:
        return inferred_name
    if not inferred_name:
        return model_name
    if inferred_name.casefold().startswith(model_name.casefold()):
        return inferred_name
    return model_name


def merge_entities(
    target: dict[str, list[str]],
    source: dict[str, list[str]],
) -> None:
    for label, values in source.items():
        target_values = target.setdefault(label, [])
        for value in values:
            if value and value not in target_values:
                target_values.append(value)


def merge_candidate_entities(
    target: dict[str, list[str]],
    source: dict[str, list[str]],
) -> None:
    source_designation = first_value(source.get("Designation"))
    if source_designation and should_replace_designation(target):
        target["Designation"] = [source_designation]
    source_without_designation = {
        label: values
        for label, values in source.items()
        if label != "Designation"
    }
    merge_entities(target, source_without_designation)


def should_replace_designation(entities: dict[str, list[str]]) -> bool:
    current = first_value(entities.get("Designation"))
    if not current:
        return True
    name = first_value(entities.get("Name"))
    if name and current.casefold() == name.casefold():
        return True
    return False


def infer_candidate_entities(text: str) -> dict[str, list[str]]:
    entities: dict[str, list[str]] = {}
    designation = infer_candidate_designation(text)
    if designation:
        entities["Designation"] = [designation]

    skills = infer_job_skills(text)
    if skills:
        entities["Skills"] = skills

    return entities


def infer_candidate_designation(text: str) -> str | None:
    for line in text.splitlines()[:8]:
        line = line.strip()
        if not line or "@" in line:
            continue
        if re.fullmatch(r"\+?\d[\d\s().-]{6,}", line):
            continue
        if infer_name(line) == line:
            continue
        match = re.search(
            r"^(.+?)\s+(?:with|experienced|skilled|specialized)\b",
            line,
            flags=re.IGNORECASE,
        )
        if match:
            title = clean_job_title(match.group(1))
            if title:
                return title
    return None


def infer_job_entities(text: str) -> dict[str, list[str]]:
    entities: dict[str, list[str]] = {}
    designation = infer_job_designation(text)
    if designation:
        entities["Designation"] = [designation]

    skills = infer_job_skills(text)
    if skills:
        entities["Skills"] = skills

    experience = re.findall(
        r"\b\d+(?:\.\d+)?\s*\+?\s*(?:years?|yrs?)"
        r"(?:\s+of\s+experience)?\b",
        text,
        flags=re.IGNORECASE,
    )
    if experience:
        entities["Years of Experience"] = list(dict.fromkeys(experience))

    return entities


def infer_job_designation(text: str) -> str | None:
    patterns = (
        r"\blooking\s+for\s+(?:a|an)\s+(.+?)\s+to\s+join\b",
        r"\bhiring\s+(?:a|an)\s+(.+?)(?:\.|,|\n|$)",
        r"\bseeking\s+(?:a|an)\s+(.+?)\s+(?:who|to|with|for)\b",
        r"\bjoin\s+(?:our\s+)?(?:team\s+)?as\s+(?:a|an)\s+(.+?)(?:\.|,|\n|$)",
    )
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if not match:
            continue
        title = clean_job_title(match.group(1))
        if title:
            return title
    return None


def clean_job_title(value: str) -> str | None:
    value = re.sub(
        r"\b(reliable|motivated|experienced|qualified|skilled|professional|ideal)\b",
        "",
        value,
        flags=re.IGNORECASE,
    )
    value = re.sub(r"^(?:and|or|,|\s)+", "", value, flags=re.IGNORECASE)
    value = re.sub(r"\s+", " ", value).strip(" .,:;-")
    words = value.split()
    if not words or len(words) > 6:
        return None
    return " ".join(word.capitalize() for word in words)


def infer_job_skills(text: str) -> list[str]:
    normalized = text.casefold()
    skill_patterns = (
        ("parcel collection", (r"\bcollecting\b", r"\bcollect\s+parcels?\b", r"\bparcel\s+collection\b")),
        ("parcel delivery", (r"\bdelivering\s+parcels?\b", r"\bdelivery\s+process\b", r"\bparcel\s+delivery\b", r"\bparcel\s+collection\s+and\s+delivery\b")),
        ("safe driving", (r"\bsafely\b", r"\bsafe\b")),
        ("time management", (r"\bon\s+time\b", r"\bpunctual\b")),
        ("customer communication", (r"\bcommunicat\w+\s+professionally\b",)),
        ("customer service", (r"\bcustomer[-\s]oriented\b", r"\bcustomer\s+experience\b")),
        ("cash-on-delivery handling", (r"\bcash[-\s]on[-\s]delivery\b",)),
        ("shipment status updates", (r"\bupdat\w+\s+shipment\s+statuses\b",)),
        ("local route knowledge", (r"\blocal\s+routes?\b",)),
        ("smartphone usage", (r"\bsmartphones?\b",)),
        ("mobile applications", (r"\bmobile\s+applications?\b", r"\bmobile\s+apps?\b")),
        ("organization", (r"\borganized\b",)),
        ("reliability", (r"\breliable\b", r"\bdependable\b")),
        ("proactivity", (r"\bproactive\b",)),
        ("fast-paced work", (r"\bfast[-\s]paced\b",)),
        ("logistics", (r"\blogistics\b",)),
    )
    skills = [
        skill
        for skill, patterns in skill_patterns
        if any(re.search(pattern, normalized) for pattern in patterns)
    ]
    return list(dict.fromkeys(skills))


def filter_entities(
    entities: dict[str, list[str]],
    allowed_fields: tuple[str, ...],
) -> dict[str, list[str]]:
    return {
        field: entities[field]
        for field in allowed_fields
        if field in entities and entities[field]
    }


def build_profile_text(
    entities: dict[str, list[str]],
    ordered_fields: tuple[str, ...],
) -> str:
    return " | ".join(
        f"{field}: {', '.join(entities[field])}"
        for field in ordered_fields
        if entities.get(field)
    )


def score_structured_profiles(
    candidate: dict[str, list[str]],
    job: dict[str, list[str]],
    weights: dict[str, float],
) -> dict[str, Any]:
    total_weight = sum(weights.values())
    if total_weight <= 0:
        raise ValueError("at least one recruitment weight must be greater than zero")
    candidate_skills = candidate.get("Skills", [])
    required_skills = job.get("Skills", [])
    matched_skills = [
        skill
        for skill in required_skills
        if any(phrase_similarity(skill, candidate_skill) >= 0.75 for candidate_skill in candidate_skills)
    ]
    missing_skills = [skill for skill in required_skills if skill not in matched_skills]
    skill_score = (
        len(matched_skills) / len(required_skills)
        if required_skills
        else 1.0
    )

    designation_score = best_phrase_score(
        candidate.get("Designation", []),
        job.get("Designation", []),
    )
    location_score = best_phrase_score(
        candidate.get("Location", []),
        job.get("Location", []),
    )
    education_score = best_phrase_score(
        candidate.get("Degree", []),
        job.get("Degree", []),
    )

    candidate_years = max_experience(candidate.get("Years of Experience", []))
    required_years = max_experience(job.get("Years of Experience", []))
    if required_years == 0:
        experience_score = 1.0
    else:
        experience_score = min(candidate_years / required_years, 1.0)

    components = {
        "skills": skill_score,
        "designation": designation_score,
        "experience": experience_score,
        "location": location_score,
        "education": education_score,
    }
    active_components = {
        "skills": bool(required_skills),
        "designation": bool(job.get("Designation")),
        "experience": required_years > 0,
        "location": bool(job.get("Location")),
        "education": bool(job.get("Degree")),
    }
    active_weight = sum(
        weights.get(name, 0.0)
        for name, active in active_components.items()
        if active
    )
    if active_weight == 0:
        raise ValueError("the job text did not contain any scorable requirements")
    normalized_weights = {
        name: (
            weights.get(name, 0.0) / active_weight
            if active_components[name]
            else 0.0
        )
        for name in components
    }
    score = sum(
        components[name] * normalized_weights.get(name, 0.0)
        for name in components
    )

    return {
        "score": round(score, 6),
        "percentage": round(score * 100, 2),
        "components": {
            name: round(value * 100, 2) for name, value in components.items()
        },
        "explanation": {
            "matched_skills": matched_skills,
            "missing_skills": missing_skills,
            "candidate_skills": candidate_skills,
            "required_skills": required_skills,
            "candidate_experience_years": candidate_years,
            "required_experience_years": required_years,
            "weights": {
                name: round(value, 4)
                for name, value in normalized_weights.items()
            },
            "active_components": [
                name for name, active in active_components.items() if active
            ],
            "decision_support_only": True,
        },
    }


def phrase_similarity(left: str, right: str) -> float:
    left_tokens = normalized_tokens(left)
    right_tokens = normalized_tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    if left_tokens == right_tokens:
        return 1.0
    return len(left_tokens & right_tokens) / len(left_tokens | right_tokens)


def best_phrase_score(candidate_values: list[str], job_values: list[str]) -> float:
    if not job_values:
        return 1.0
    if not candidate_values:
        return 0.0
    return max(
        phrase_similarity(candidate_value, job_value)
        for candidate_value in candidate_values
        for job_value in job_values
    )


def normalized_tokens(value: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9+#.]+", value.casefold())
        if token
    }


def max_experience(values: list[str]) -> float:
    years = []
    for value in values:
        matches = re.findall(r"\d+(?:\.\d+)?", value)
        years.extend(float(match) for match in matches)
    return max(years, default=0.0)


def enrich_entities_from_text(
    entities: dict[str, list[str]],
    text: str,
) -> None:
    if not entities.get("Designation") and entities.get("Name"):
        entities["Designation"] = entities["Name"]

    if not entities.get("Years of Experience"):
        experience_patterns = re.findall(
            r"\b\d+(?:\.\d+)?\s*\+?\s*(?:years?|yrs?)"
            r"(?:\s+of\s+experience)?\b",
            text,
            flags=re.IGNORECASE,
        )
        if experience_patterns:
            entities["Years of Experience"] = experience_patterns
