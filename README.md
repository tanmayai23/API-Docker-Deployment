# Project 2: API + Docker Deployment

Wraps the trained churn model from Project 1 in a FastAPI app and ships it as a Docker container. FastAPI gives automatic Swagger docs and is the standard choice for ML model APIs.

## Project structure

```
.
├── app/
│   └── main.py
├── models/
│   └── churn_model.pkl     # trained sklearn pipeline from Project 1
├── requirements.txt
├── Dockerfile
├── sample_request.json
└── README.md
```

## Endpoints

| Method | Path       | Description                          |
| ------ | ---------- | ------------------------------------ |
| GET    | `/`        | Liveness message                     |
| POST   | `/predict` | Returns churn label + probability    |
| GET    | `/docs`    | Auto-generated Swagger UI            |

## Run locally (no Docker)

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open: http://127.0.0.1:8000/docs

## Build and run with Docker

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

Open: http://localhost:8000/docs

## Example request

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d @sample_request.json
```

## Example response

```json
{
  "churn_prediction": 1,
  "churn_probability": 0.7421
}
```

## Notes

- `models/churn_model.pkl` must exist before building the image — the Dockerfile copies it into the container via `COPY . .`.
- The pickled object is the full sklearn `Pipeline` (preprocessing + classifier) from Project 1, so the API accepts raw categorical/numeric fields.
- SHAP is only used in the training notebook, so it's not in `requirements.txt`.

## Deliverables

- `app/main.py`
- `requirements.txt`
- `Dockerfile`
- `README.md`
- `sample_request.json`
- Screenshot of Swagger UI or curl output
