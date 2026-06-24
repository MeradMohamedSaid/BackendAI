from pathlib import Path

import numpy as np

from app.config import Settings
from app.services.recruitment_service import (
    RecruitmentService,
    build_profile_text,
    cosine_similarity,
    filter_entities,
)


def test_default_model_dir_points_to_bundled_artifacts():
    settings = Settings()
    expected = Path(__file__).resolve().parents[1] / "models" / "recruitment"
    expected_ner = Path(__file__).resolve().parents[2] / "ModelsAI" / "resume_ner_final"
    assert settings.resolved_model_dir == expected.resolve()
    assert settings.resolved_resume_ner_model_dir == expected_ner.resolve()


def test_cosine_similarity_orders_closest_vector_first():
    query = np.array([1.0, 0.0], dtype=np.float32)
    matrix = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5]], dtype=np.float32)
    scores = cosine_similarity(query, matrix)
    assert int(np.argmax(scores)) == 1
    assert scores[1] == 1.0


def test_filter_entities_and_profile_text():
    entities = {
        "Skills": ["Python", "FastAPI"],
        "Designation": ["Backend Engineer"],
        "Email": ["private@example.com"],
    }
    filtered = filter_entities(entities, ("Skills", "Designation"))
    assert filtered == {
        "Skills": ["Python", "FastAPI"],
        "Designation": ["Backend Engineer"],
    }
    assert (
        build_profile_text(filtered, ("Designation", "Skills"))
        == "Designation: Backend Engineer | Skills: Python, FastAPI"
    )


def test_finalized_model_artifacts_load_and_align():
    settings = Settings()
    service = RecruitmentService(
        settings.resolved_model_dir,
        settings.resolved_resume_ner_model_dir,
    )
    service.load()
    metadata = service.metadata()

    assert metadata["jobs"] == 200
    assert metadata["ner_engine"] in {"transformers", "spacy"}
    assert "Skills" in metadata["labels"]
    assert metadata["candidates"] == 300
    assert metadata["job_vector_shape"] == [200, 384]
    assert metadata["candidate_vector_shape"] == [300, 384]

    matches = service.match_jobs_for_candidate(0, 3)
    assert len(matches) == 3
    assert matches[0]["score"] >= matches[1]["score"]
    assert 0 <= matches[0]["percentage"] <= 100
