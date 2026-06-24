# QutaHire Recruitment AI

`BackendAI` is the private FastAPI service for the recruitment platform. It
combines the existing PDF/resume parser with the finalized trained recruitment
engine and its local model artifacts.

## Run

```bash
cd BackendAI
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --host 0.0.0.0 --port 1307 --reload
```

Interactive documentation is available at `http://127.0.0.1:1307/docs`.

## Recruitment endpoints

- `GET /health`
- `GET /metadata`
- `POST /extract-entities`
- `POST /cv/extract`
- `POST /job/extract`
- `POST /cv/vectorize`
- `POST /job/vectorize`
- `POST /vectors/match`
- `POST /match-candidate-to-jobs`
- `POST /match-job-to-candidates`
- `POST /match-vector-to-jobs`
- `POST /match-vector-to-candidates`
- `POST /recruitment/evaluate`
- `POST /recruitment/rank-candidates`

The previous PDF endpoints remain available:

- `POST /extract-text`
- `POST /extract-text/v2`
- `POST /parse-resume`

## Example

```bash
curl -X POST http://127.0.0.1:1307/match-job-to-candidates \
  -H "Content-Type: application/json" \
  -d '{"job_index": 0, "top_k": 5}'
```

Each ranked result includes the cosine `score`, a display-friendly
`percentage`, its dataset `index`, and the corresponding source `record`.

For live candidates that are not part of the bundled vector dataset, use
`/recruitment/evaluate` or `/recruitment/rank-candidates`. These routes extract
the candidate and job entities, calculate weighted skill, designation,
experience, location, and education alignment, and return an audit-friendly
explanation of matched and missing requirements.

## Model artifacts

The bundled model path is:

```txt
models/recruitment
```

Override it with `AI_ENGINE_MODEL_DIR`.

The finalized repository includes saved candidate/job vectors but not the
original embedding model that produced them. Existing vectors can therefore be
retrieved and matched, while requests to create a new vector from a structured
object return `501` until that embedding artifact is supplied.
