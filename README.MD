# 🧠 Face Recognition API (FastAPI + ArcFace)

A lightweight face registration and verification API built with **FastAPI** and **InsightFace (ArcFace, buffalo_l)**. It turns faces into embeddings and decides whether two faces belong to the same person using cosine similarity. I built it for delivery and identity-matching use cases, where a person's identity has to be confirmed from a photo.

## How it works

1. **Register:** upload 3 photos of a person (front, left, right). The API detects the face in each one, extracts a 512-dimensional ArcFace embedding, and returns the 3 embeddings to the caller.
2. **Store:** the calling application stores those embeddings (the API itself does not keep a face database).
3. **Verify:** send a new photo plus the stored embeddings. The API embeds the new face, compares it with the stored ones using **cosine similarity**, and returns a match decision with a confidence score. The default threshold is **0.6**.

## Features

- Face registration from 3 angles for more robust matching
- Embedding-based verification with a confidence score and threshold in the response
- Picks the highest-confidence face when a photo contains several faces
- API-key authentication on every route except the health check and docs
- Per-IP rate limiting (SlowAPI)
- CORS restricted to your own frontend
- Model loaded once at startup, not per request
- Interactive API docs at `/docs`

## Tech stack

FastAPI · Uvicorn · InsightFace (ArcFace `buffalo_l`) · ONNX Runtime · OpenCV · NumPy · SlowAPI · python-dotenv

## API

All routes except `/` and `/docs` need the header `x-api-key: <your key>`.

| Method | Route | Input | Rate limit |
|---|---|---|---|
| GET | `/` | none (health check) | 20/min |
| POST | `/register-face` | `front`, `left`, `right` image files | 10/min |
| POST | `/verify-face` | `file` (image) and `stored_encodings` (JSON string) | 20/min |

### Register a face

```bash
curl -X POST http://127.0.0.1:8000/register-face \
  -H "x-api-key: your_key" \
  -F "front=@front.jpg" -F "left=@left.jpg" -F "right=@right.jpg"
```

Returns `{"success": true, "encodings": {"front": [...], "left": [...], "right": [...]}}`, or `{"success": false, "message": "Face not detected in one or more images"}`.

### Verify a face

```bash
curl -X POST http://127.0.0.1:8000/verify-face \
  -H "x-api-key: your_key" \
  -F "file=@selfie.jpg" \
  -F 'stored_encodings={"front": [...], "left": [...], "right": [...]}'
```

The comparison result contains `success`, `match` (true/false), `confidence` (cosine similarity) and the `threshold` used.

## Run it locally

```bash
git clone https://github.com/Harsh-4002/Face-Recognition-Ai.git
cd Face-Recognition-Ai
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# create a .env file
echo "API_KEY=your_key" > .env

uvicorn main:app --reload
```

Then open http://127.0.0.1:8000/docs. The first start downloads the `buffalo_l` model, so it needs an internet connection once. Before deploying, set your frontend URL in the CORS `allow_origins` list in `main.py`.

## Known limitations and next steps

- The match threshold (0.6) is a default and has not been benchmarked on a labelled dataset yet
- No liveness or anti-spoofing check, so a printed photo could pass
- Uploaded images are written to a local `uploads/` folder with fixed file names. A production version should use unique temporary files and delete them after processing
- Embeddings are biometric data, so the calling application should store them encrypted and get user consent

## Project structure

```text
main.py                      FastAPI app, routes, API-key middleware, rate limiting
services/arcface_service.py  model loading, embedding extraction, cosine comparison
utils/                       helpers
requirements.txt             pinned dependencies
```
