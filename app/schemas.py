from typing import Any, List, Literal, Optional

from pydantic import BaseModel, Field

class ExtractTextResponse(BaseModel):
    success: bool
    file_url: Optional[str] = None
    extracted_text: str



class ParseResumeResponse(BaseModel):
    name: Optional[str]
    email: Optional[str]
    phone: Optional[str]
    skills: List[str]


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1)


class VectorRequest(BaseModel):
    vector: list[float] = Field(..., min_length=1)
    top_k: int | None = None


class StructuredCVVectorRequest(BaseModel):
    resume_id: str | None = None
    candidate_index: int | None = Field(default=None, ge=0)
    structured_cv: dict[str, Any] | None = None


class StructuredJobVectorRequest(BaseModel):
    job_id: str | None = None
    job_index: int | None = Field(default=None, ge=0)
    structured_job: dict[str, Any] | None = None


class VectorsMatchRequest(BaseModel):
    cv_vector: list[float] = Field(..., min_length=1)
    job_vector: list[float] | None = Field(default=None, min_length=1)
    job_vectors: list[list[float]] | None = None
    top_k: int | None = None


class MatchCandidateRequest(BaseModel):
    resume_id: str | None = None
    candidate_index: int | None = Field(default=None, ge=0)
    top_k: int | None = None


class MatchJobRequest(BaseModel):
    job_id: str | None = None
    job_index: int | None = Field(default=None, ge=0)
    top_k: int | None = None


class CandidateText(BaseModel):
    candidate_id: str
    text: str = Field(..., min_length=1)


class RecruitmentWeights(BaseModel):
    skills: float = Field(default=0.55, ge=0)
    designation: float = Field(default=0.20, ge=0)
    experience: float = Field(default=0.15, ge=0)
    location: float = Field(default=0.05, ge=0)
    education: float = Field(default=0.05, ge=0)


class EvaluateCandidateRequest(BaseModel):
    candidate_text: str = Field(..., min_length=1)
    job_text: str = Field(..., min_length=1)
    weights: RecruitmentWeights = Field(default_factory=RecruitmentWeights)


class RankCandidatesRequest(BaseModel):
    job_text: str = Field(..., min_length=1)
    candidates: list[CandidateText] = Field(..., min_length=1)
    top_k: int | None = None
    algorithm: Literal["cosine", "nsga2"] = "cosine"
    objectives: list[str] = Field(
        default_factory=lambda: [
            "skills",
            "designation",
            "experience",
            "location",
            "education",
        ],
    )
    weights: RecruitmentWeights = Field(default_factory=RecruitmentWeights)


class CandidateEvaluationResponse(BaseModel):
    score: float
    percentage: float
    components: dict[str, float]
    explanation: dict[str, Any]
    structured_cv: dict[str, Any]
    structured_job: dict[str, Any]


class RankedCandidate(BaseModel):
    candidate_id: str
    rank: int
    pareto_front: int | None = None
    crowding_distance: float | None = None
    evaluation: CandidateEvaluationResponse


class RankedCandidatesResponse(BaseModel):
    structured_job: dict[str, Any]
    algorithm: str
    objectives: list[str]
    rankings: list[RankedCandidate]


class EntityResponse(BaseModel):
    entities: dict[str, list[str]]


class CVExtractionResponse(BaseModel):
    structured_cv: dict[str, Any]


class JobExtractionResponse(BaseModel):
    structured_job: dict[str, Any]


class VectorBuildResponse(BaseModel):
    source: dict[str, Any]
    vector: list[float]
    vector_width: int


class VectorPairMatchResponse(BaseModel):
    score: float | None = None
    matches: list[dict[str, Any]] | None = None


class MatchResult(BaseModel):
    score: float
    percentage: float | None = None
    index: int
    record: dict[str, Any]


class MatchResponse(BaseModel):
    query: dict[str, Any]
    matches: list[MatchResult]
