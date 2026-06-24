from fastapi.testclient import TestClient

from app.main import app


def test_health_metadata_and_ranked_matching():
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["models_loaded"] is True

        metadata = client.get("/metadata")
        assert metadata.status_code == 200
        assert metadata.json()["ner_engine"] in {"transformers", "spacy"}
        assert metadata.json()["job_vector_shape"] == [200, 384]

        response = client.post(
            "/match-job-to-candidates",
            json={"job_index": 0, "top_k": 3},
        )
        assert response.status_code == 200
        matches = response.json()["matches"]
        assert len(matches) == 3
        assert matches[0]["score"] >= matches[1]["score"]


def test_cv_and_job_extraction():
    with TestClient(app) as client:
        cv_response = client.post(
            "/cv/extract",
            json={
                "text": (
                    "Backend Engineer with Python, PostgreSQL and FastAPI. "
                    "5 years of experience."
                )
            },
        )
        assert cv_response.status_code == 200
        assert "structured_cv" in cv_response.json()

        job_response = client.post(
            "/job/extract",
            json={
                "text": (
                    "Hiring a Backend Engineer with Python and PostgreSQL. "
                    "3 years of experience required."
                )
            },
        )
        assert job_response.status_code == 200
        assert "structured_job" in job_response.json()


def test_job_extraction_uses_description_fallback():
    with TestClient(app) as client:
        response = client.post(
            "/job/extract",
            json={
                "text": (
                    "SwiftExpress is looking for a reliable and motivated "
                    "Delivery Agent to join our growing logistics team. The "
                    "ideal candidate will be responsible for collecting and "
                    "delivering parcels safely and on time, communicating "
                    "professionally with customers, handling cash-on-delivery "
                    "transactions when required, updating shipment statuses "
                    "through our system, and ensuring an excellent customer "
                    "experience throughout the delivery process. Candidates "
                    "should be punctual, organized, customer-oriented, familiar "
                    "with local routes, comfortable using smartphones and "
                    "mobile applications, and capable of working efficiently "
                    "in a fast-paced environment."
                )
            },
        )

        assert response.status_code == 200
        entities = response.json()["structured_job"]["entities"]
        assert entities["Designation"] == ["Delivery Agent"]
        assert "parcel delivery" in entities["Skills"]
        assert "cash-on-delivery handling" in entities["Skills"]
        assert "local route knowledge" in entities["Skills"]


def test_live_candidate_ranking_is_explainable():
    with TestClient(app) as client:
        response = client.post(
            "/recruitment/rank-candidates",
            json={
                "job_text": (
                    "Backend Engineer requiring Python and PostgreSQL. "
                    "3 years of experience."
                ),
                "candidates": [
                    {
                        "candidate_id": "strong",
                        "text": (
                            "Backend Engineer skilled in Python and PostgreSQL "
                            "with 5 years of experience."
                        ),
                    },
                    {
                        "candidate_id": "weak",
                        "text": "Graphic Designer skilled in Photoshop.",
                    },
                ],
                "top_k": 2,
            },
        )
        assert response.status_code == 200
        rankings = response.json()["rankings"]
        assert rankings[0]["candidate_id"] == "strong"
        assert rankings[0]["evaluation"]["explanation"]["decision_support_only"]


def test_delivery_candidate_ranks_above_unrelated_candidate():
    with TestClient(app) as client:
        response = client.post(
            "/recruitment/rank-candidates",
            json={
                "job_text": (
                    "SwiftExpress is looking for a reliable and motivated "
                    "Delivery Agent to join our growing logistics team. The "
                    "ideal candidate will be responsible for collecting and "
                    "delivering parcels safely and on time, communicating "
                    "professionally with customers, handling cash-on-delivery "
                    "transactions when required, updating shipment statuses "
                    "through our system, and ensuring an excellent customer "
                    "experience throughout the delivery process. Candidates "
                    "should be punctual, organized, customer-oriented, familiar "
                    "with local routes, comfortable using smartphones and "
                    "mobile applications, and capable of working efficiently "
                    "in a fast-paced environment."
                ),
                "candidates": [
                    {
                        "candidate_id": "delivery-fit",
                        "text": (
                            "Ahmed Benali\nahmed.benali@example.com\n"
                            "Delivery Agent with 3 years of experience in "
                            "parcel collection and delivery. Reliable, "
                            "punctual, familiar with local routes, handles "
                            "cash-on-delivery transactions, updates shipment "
                            "statuses using mobile applications, and "
                            "communicates professionally with customers."
                        ),
                    },
                    {
                        "candidate_id": "office-mismatch",
                        "text": (
                            "Sara Haddad\nsara@example.com\nAdministrative "
                            "assistant experienced in document filing, "
                            "scheduling meetings, data entry, and preparing "
                            "reports."
                        ),
                    },
                ],
                "top_k": 2,
                "algorithm": "nsga2",
            },
        )

        assert response.status_code == 200
        rankings = response.json()["rankings"]
        assert rankings[0]["candidate_id"] == "delivery-fit"
        assert rankings[0]["evaluation"]["components"]["skills"] > 0
