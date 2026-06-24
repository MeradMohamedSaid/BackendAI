import math
import os
import re
from collections import Counter
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, File, Form, UploadFile

from app.config import get_settings
from app.schemas import (
    CandidateEvaluationResponse,
    CVExtractionResponse,
    EntityResponse,
    ExtractTextResponse,
    JobExtractionResponse,
    MatchCandidateRequest,
    MatchJobRequest,
    MatchResponse,
    ParseResumeResponse,
    RankCandidatesRequest,
    RankedCandidate,
    RankedCandidatesResponse,
    EvaluateCandidateRequest,
    StructuredCVVectorRequest,
    StructuredJobVectorRequest,
    TextRequest,
    VectorBuildResponse,
    VectorPairMatchResponse,
    VectorRequest,
    VectorsMatchRequest,
)
from app.services.pdf_service import (
    download_file,
    extract_text_from_pdf,
    extract_text_from_pdf_v2,
    save_upload_file,
)
from app.services.recruitment_service import RecruitmentService
from app.utils.text_cleaner import clean_text


settings = get_settings()
recruitment = RecruitmentService(
    settings.resolved_model_dir,
    settings.resolved_resume_ner_model_dir,
)


def nsga2_environmental_selection(evaluations, objectives):
    """Order alternatives using NSGA-II fronts and crowding distance."""
    size = len(evaluations)
    dominates = [[] for _ in range(size)]
    domination_count = [0] * size
    fronts = [[]]

    def values(index):
        components = evaluations[index][1]["components"]
        return [float(components.get(objective, 0.0)) for objective in objectives]

    for left in range(size):
        left_values = values(left)
        for right in range(left + 1, size):
            right_values = values(right)
            left_dominates = (
                all(a >= b for a, b in zip(left_values, right_values))
                and any(a > b for a, b in zip(left_values, right_values))
            )
            right_dominates = (
                all(b >= a for a, b in zip(left_values, right_values))
                and any(b > a for a, b in zip(left_values, right_values))
            )
            if left_dominates:
                dominates[left].append(right)
                domination_count[right] += 1
            elif right_dominates:
                dominates[right].append(left)
                domination_count[left] += 1

    fronts[0] = [
        index for index, count in enumerate(domination_count) if count == 0
    ]
    current = 0
    while current < len(fronts) and fronts[current]:
        next_front = []
        for index in fronts[current]:
            for dominated_index in dominates[index]:
                domination_count[dominated_index] -= 1
                if domination_count[dominated_index] == 0:
                    next_front.append(dominated_index)
        if next_front:
            fronts.append(next_front)
        current += 1

    ordered = []
    for front_number, front in enumerate(fronts, start=1):
        distances = {index: 0.0 for index in front}
        if len(front) <= 2:
            distances = {index: math.inf for index in front}
        else:
            for objective in objectives:
                sorted_front = sorted(
                    front,
                    key=lambda index: evaluations[index][1]["components"].get(
                        objective, 0.0
                    ),
                )
                minimum = evaluations[sorted_front[0]][1]["components"].get(
                    objective, 0.0
                )
                maximum = evaluations[sorted_front[-1]][1]["components"].get(
                    objective, 0.0
                )
                distances[sorted_front[0]] = math.inf
                distances[sorted_front[-1]] = math.inf
                if maximum == minimum:
                    continue
                for position in range(1, len(sorted_front) - 1):
                    index = sorted_front[position]
                    if math.isinf(distances[index]):
                        continue
                    previous_value = evaluations[
                        sorted_front[position - 1]
                    ][1]["components"].get(objective, 0.0)
                    next_value = evaluations[
                        sorted_front[position + 1]
                    ][1]["components"].get(objective, 0.0)
                    distances[index] += (
                        next_value - previous_value
                    ) / (maximum - minimum)

        for index in sorted(
            front,
            key=lambda item: (
                distances[item],
                evaluations[item][1]["percentage"],
            ),
            reverse=True,
        ):
            candidate_id, evaluation = evaluations[index]
            ordered.append(
                (candidate_id, evaluation, front_number, distances[index])
            )
    return ordered


def text_cosine_similarity(left, right):
    left_counts = Counter(re.findall(r"[a-z0-9+#.]+", left.casefold()))
    right_counts = Counter(re.findall(r"[a-z0-9+#.]+", right.casefold()))
    if not left_counts or not right_counts:
        return 0.0
    shared = left_counts.keys() & right_counts.keys()
    numerator = sum(left_counts[token] * right_counts[token] for token in shared)
    left_norm = math.sqrt(sum(value * value for value in left_counts.values()))
    right_norm = math.sqrt(sum(value * value for value in right_counts.values()))
    return numerator / (left_norm * right_norm) if left_norm and right_norm else 0.0


@asynccontextmanager
async def lifespan(_: FastAPI):
    recruitment.load()
    yield


app = FastAPI(
    title="QutaHire Recruitment AI",
    version="2.0.0",
    description=(
        "Resume extraction, trained entity recognition, candidate/job vectors, "
        "and explainable similarity ranking."
    ),
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "qutahire-recruitment-ai",
        "models_loaded": recruitment.loaded,
    }


@app.get("/metadata")
def metadata() -> dict:
    return recruitment.metadata()


@app.post("/extract-entities", response_model=EntityResponse)
def extract_entities(payload: TextRequest) -> EntityResponse:
    return EntityResponse(entities=recruitment.extract_entities(payload.text))


@app.post("/cv/extract", response_model=CVExtractionResponse)
def extract_cv(payload: TextRequest) -> CVExtractionResponse:
    return CVExtractionResponse(structured_cv=recruitment.extract_cv(payload.text))


@app.post("/job/extract", response_model=JobExtractionResponse)
def extract_job(payload: TextRequest) -> JobExtractionResponse:
    return JobExtractionResponse(structured_job=recruitment.extract_job(payload.text))


@app.post("/cv/vectorize", response_model=VectorBuildResponse)
def vectorize_cv(payload: StructuredCVVectorRequest) -> VectorBuildResponse:
    if (
        payload.structured_cv is not None
        and payload.resume_id is None
        and payload.candidate_index is None
    ):
        raise HTTPException(
            status_code=501,
            detail=(
                "The finalized artifacts contain stored candidate vectors but not "
                "the original embedding model. Use resume_id or candidate_index."
            ),
        )
    try:
        index, record, vector = recruitment.get_candidate_vector(
            payload.resume_id,
            payload.candidate_index,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("'")) from exc
    except (ValueError, IndexError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return VectorBuildResponse(
        source={"candidate_index": index, "candidate": record},
        vector=vector,
        vector_width=len(vector),
    )


@app.post("/job/vectorize", response_model=VectorBuildResponse)
def vectorize_job(payload: StructuredJobVectorRequest) -> VectorBuildResponse:
    if (
        payload.structured_job is not None
        and payload.job_id is None
        and payload.job_index is None
    ):
        raise HTTPException(
            status_code=501,
            detail=(
                "The finalized artifacts contain stored job vectors but not the "
                "original embedding model. Use job_id or job_index."
            ),
        )
    try:
        index, record, vector = recruitment.get_job_vector(
            payload.job_id,
            payload.job_index,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("'")) from exc
    except (ValueError, IndexError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return VectorBuildResponse(
        source={"job_index": index, "job": record},
        vector=vector,
        vector_width=len(vector),
    )


@app.post("/vectors/match", response_model=VectorPairMatchResponse)
def match_vectors(payload: VectorsMatchRequest) -> VectorPairMatchResponse:
    top_k = normalize_top_k(payload.top_k)
    if payload.job_vector is not None and payload.job_vectors is not None:
        raise HTTPException(
            status_code=422,
            detail="send job_vector or job_vectors, not both",
        )

    try:
        if payload.job_vector is not None:
            return VectorPairMatchResponse(
                score=recruitment.score_vectors(
                    payload.cv_vector,
                    payload.job_vector,
                )
            )
        if payload.job_vectors is not None:
            return VectorPairMatchResponse(
                matches=recruitment.rank_vectors(
                    payload.cv_vector,
                    payload.job_vectors,
                    top_k,
                )
            )
        return VectorPairMatchResponse(
            matches=recruitment.match_jobs_for_vector(
                payload.cv_vector,
                top_k,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/match-candidate-to-jobs", response_model=MatchResponse)
def match_candidate_to_jobs(payload: MatchCandidateRequest) -> MatchResponse:
    index = resolve_candidate_index(payload)
    matches = recruitment.match_jobs_for_candidate(
        index,
        normalize_top_k(payload.top_k),
    )
    return MatchResponse(
        query={
            "candidate_index": index,
            "candidate": recruitment.candidate_records[index],
        },
        matches=matches,
    )


@app.post("/match-job-to-candidates", response_model=MatchResponse)
def match_job_to_candidates(payload: MatchJobRequest) -> MatchResponse:
    index = resolve_job_index(payload)
    matches = recruitment.match_candidates_for_job(
        index,
        normalize_top_k(payload.top_k),
    )
    return MatchResponse(
        query={"job_index": index, "job": recruitment.job_records[index]},
        matches=matches,
    )


@app.post("/match-vector-to-jobs", response_model=MatchResponse)
def match_vector_to_jobs(payload: VectorRequest) -> MatchResponse:
    try:
        matches = recruitment.match_jobs_for_vector(
            payload.vector,
            normalize_top_k(payload.top_k),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return MatchResponse(
        query={"vector_width": len(payload.vector)},
        matches=matches,
    )


@app.post("/match-vector-to-candidates", response_model=MatchResponse)
def match_vector_to_candidates(payload: VectorRequest) -> MatchResponse:
    try:
        matches = recruitment.match_candidates_for_vector(
            payload.vector,
            normalize_top_k(payload.top_k),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return MatchResponse(
        query={"vector_width": len(payload.vector)},
        matches=matches,
    )


@app.post(
    "/recruitment/evaluate",
    response_model=CandidateEvaluationResponse,
)
def evaluate_candidate(
    payload: EvaluateCandidateRequest,
) -> CandidateEvaluationResponse:
    try:
        result = recruitment.evaluate_candidate(
            payload.candidate_text,
            payload.job_text,
            payload.weights.model_dump(),
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return CandidateEvaluationResponse(**result)


@app.post(
    "/recruitment/rank-candidates",
    response_model=RankedCandidatesResponse,
)
def rank_live_candidates(
    payload: RankCandidatesRequest,
) -> RankedCandidatesResponse:
    allowed_objectives = {
        "skills",
        "designation",
        "experience",
        "location",
        "education",
    }
    objectives = list(dict.fromkeys(payload.objectives))
    invalid = [item for item in objectives if item not in allowed_objectives]
    if invalid:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported objectives: {', '.join(invalid)}",
        )
    if payload.algorithm == "nsga2" and len(objectives) < 2:
        raise HTTPException(
            status_code=422,
            detail="NSGA-II requires at least two objectives",
        )

    top_k = min(normalize_top_k(payload.top_k), len(payload.candidates))
    evaluations = []
    for candidate in payload.candidates:
        result = recruitment.evaluate_candidate(
            candidate.text,
            payload.job_text,
            payload.weights.model_dump(),
        )
        evaluations.append((candidate.candidate_id, result))

    if payload.algorithm == "nsga2":
        ordered = nsga2_environmental_selection(evaluations, objectives)
        rankings = [
            RankedCandidate(
                candidate_id=candidate_id,
                rank=rank,
                pareto_front=front,
                crowding_distance=None if math.isinf(distance) else round(distance, 6),
                evaluation=CandidateEvaluationResponse(**evaluation),
            )
            for rank, (candidate_id, evaluation, front, distance) in enumerate(
                ordered[:top_k],
                start=1,
            )
        ]
        algorithm = "NSGA-II"
        response_objectives = objectives
    else:
        candidate_texts = {
            candidate.candidate_id: candidate.text
            for candidate in payload.candidates
        }
        cosine_rankings = []
        for candidate_id, evaluation in evaluations:
            similarity = text_cosine_similarity(
                candidate_texts[candidate_id],
                payload.job_text,
            )
            cosine_rankings.append(
                (
                    candidate_id,
                    {
                        **evaluation,
                        "score": round(similarity, 6),
                        "percentage": round(similarity * 100, 2),
                        "explanation": {
                            **evaluation["explanation"],
                            "cosine_similarity": round(similarity, 6),
                        },
                    },
                )
            )
        cosine_rankings.sort(key=lambda item: item[1]["score"], reverse=True)
        rankings = [
            RankedCandidate(
                candidate_id=candidate_id,
                rank=rank,
                evaluation=CandidateEvaluationResponse(**evaluation),
            )
            for rank, (candidate_id, evaluation) in enumerate(
                cosine_rankings[:top_k],
                start=1,
            )
        ]
        algorithm = "Cosine Similarity"
        response_objectives = []
    structured_job = (
        rankings[0].evaluation.structured_job
        if rankings
        else recruitment.extract_job(payload.job_text)
    )
    return RankedCandidatesResponse(
        structured_job=structured_job,
        algorithm=algorithm,
        objectives=response_objectives,
        rankings=rankings,
    )


@app.post("/extract-text", response_model=ExtractTextResponse)
async def extract_text_endpoint(
    file_url: str = Form(None),
    file: UploadFile = File(None)
):
    if not file_url and not file:
        raise HTTPException(status_code=400, detail="Must provide either file_url or file")

    temp_path = None
    try:
        if file:
            temp_path = save_upload_file(file)
            file_identifier = file.filename
        else:
            temp_path = await download_file(file_url)
            file_identifier = file_url

        raw_text = extract_text_from_pdf(temp_path)
        cleaned = clean_text(raw_text)

        return ExtractTextResponse(
            success=True,
            file_url=file_identifier,
            extracted_text=cleaned,
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Extraction failed: {str(e)}")
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def normalize_top_k(top_k: int | None) -> int:
    value = top_k or settings.top_k_default
    if value < 1:
        raise HTTPException(status_code=422, detail="top_k must be at least 1")
    return min(value, settings.top_k_max)


def resolve_candidate_index(payload: MatchCandidateRequest) -> int:
    try:
        return recruitment.resolve_candidate_index(
            payload.resume_id,
            payload.candidate_index,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("'")) from exc
    except (ValueError, IndexError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def resolve_job_index(payload: MatchJobRequest) -> int:
    try:
        return recruitment.resolve_job_index(payload.job_id, payload.job_index)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("'")) from exc
    except (ValueError, IndexError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/extract-text/v2", response_model=ExtractTextResponse)
async def extract_text_v2_endpoint(
    file_url: str = Form(None),
    file: UploadFile = File(None)
):
    if not file_url and not file:
        raise HTTPException(status_code=400, detail="Must provide either file_url or file")

    temp_path = None
    try:
        if file:
            temp_path = save_upload_file(file)
            file_identifier = file.filename
        else:
            temp_path = await download_file(file_url)
            file_identifier = file_url

        raw_text = extract_text_from_pdf_v2(temp_path)
        if not raw_text:
             raise ValueError("Could not extract any text.")

        cleaned = clean_text(raw_text)

        return ExtractTextResponse(
            success=True,
            file_url=file_identifier,
            extracted_text=cleaned,
        )

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Extraction failed: {str(e)}")
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/parse-resume", response_model=ParseResumeResponse)
async def parse_resume_endpoint(
    text: str = Form(None),
    file_url: str = Form(None),
    file: UploadFile = File(None)
):
    if not text and not file_url and not file:
        raise HTTPException(status_code=400, detail="Must provide text, file_url or file")

    temp_path = None
    try:
        raw_text = text
        if not raw_text:
            if file:
                temp_path = save_upload_file(file)
            elif file_url:
                temp_path = await download_file(file_url)

            if temp_path:
                raw_text = extract_text_from_pdf(temp_path)

        if not raw_text:
             raise ValueError("Could not extract any text.")

        cleaned = clean_text(raw_text)
        result = recruitment.parse_resume_summary(raw_text, cleaned)
        return ParseResumeResponse(**result)

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Parsing failed: {str(e)}")
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
