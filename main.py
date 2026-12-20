from fastapi import FastAPI, Form, UploadFile, File, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import shutil
import uuid
import os
import json
from dotenv import load_dotenv

from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.middleware import SlowAPIMiddleware

from services.arcface_service import get_face_encoding, compare_faces


# -------------------------
# LOAD ENV
# -------------------------
load_dotenv()

API_KEY = os.getenv("API_KEY")


# -------------------------
# APP
# -------------------------
app = FastAPI(
    title="Face Recognition API",
    # docs_url="None",
    # redoc_url=None,
    # openapi_url=None
)


# -------------------------
# CORS
# -------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "YOUR_FRONTEND_URL",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# -------------------------
# RATE LIMITING
# -------------------------
limiter = Limiter(key_func=get_remote_address)

app.state.limiter = limiter

app.add_middleware(SlowAPIMiddleware)


# -------------------------
# UPLOAD DIR
# -------------------------
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


# -------------------------
# API KEY MIDDLEWARE
@app.middleware("http")
async def verify_api_key(request: Request, call_next):

    excluded_paths = [
        "/",
        "/docs",
        "/openapi.json",
        "/docs/oauth2-redirect"
    ]

    # Skip protected routes
    if request.url.path in excluded_paths:
        return await call_next(request)

    client_key = request.headers.get("x-api-key")

    if client_key != API_KEY:
        return JSONResponse(
            status_code=401,
            content={"detail": "Invalid API Key"}
        )

    response = await call_next(request)

    return response
# -------------------------
# HEALTH CHECK
# -------------------------
@app.get("/")
@limiter.limit("20/minute")
def home(request: Request):
    return {"message": "Face Recognition running"}


# -------------------------
# SAVE FILE HELPER
# -------------------------
def save_file(file: UploadFile, name: str):

    ext = os.path.splitext(name)[1] or ".jpg"
    path = f"{UPLOAD_DIR}/{uuid.uuid4().hex}{ext}"

    with open(path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    return path


def remove_files(*paths):
    for p in paths:
        try:
            os.remove(p)
        except OSError:
            pass


# -------------------------
# REGISTER FACE (3 ANGLES)
# -------------------------
@app.post("/register-face")
@limiter.limit("10/minute")
async def register_face(
    request: Request,
    front: UploadFile = File(...),
    left: UploadFile = File(...),
    right: UploadFile = File(...)
):

    front_path = save_file(front, "front.jpg")
    left_path = save_file(left, "left.jpg")
    right_path = save_file(right, "right.jpg")

    try:
        front_enc = get_face_encoding(front_path)
        left_enc = get_face_encoding(left_path)
        right_enc = get_face_encoding(right_path)
    finally:
        remove_files(front_path, left_path, right_path)

    if not all([front_enc, left_enc, right_enc]):
        return {
            "success": False,
            "message": "Face not detected in one or more images"
        }

    return {
        "success": True,
        "encodings": {
            "front": front_enc,
            "left": left_enc,
            "right": right_enc
        }
    }


# -------------------------
# VERIFY FACE
# -------------------------
@app.post("/verify-face")
@limiter.limit("20/minute")
async def verify_face(
    request: Request,
    file: UploadFile = File(...),
    stored_encodings: str = Form(...)
):

    file_path = save_file(file, "verify.jpg")

    try:
        new_encoding = get_face_encoding(file_path)
    finally:
        remove_files(file_path)

    if new_encoding is None:
        return {
            "success": False,
            "message": "No face detected"
        }

    if not stored_encodings:
        return {
            "success": False,
            "message": "Stored encoding missing"
        }
    try:

     data = json.loads(stored_encodings)
    except Exception:
        return {
        "success": False,
        "message": "Invalid stored_encodings JSON"
    }

    scores = [
        compare_faces(data["front"], new_encoding)["confidence"],
        compare_faces(data["left"], new_encoding)["confidence"],
        compare_faces(data["right"], new_encoding)["confidence"],
    ]

    best_score = max(scores)

    threshold = 0.6

    return {
        "success": True,
        "match": bool(best_score > threshold),
        "confidence": float(best_score),
        "threshold": threshold
    }

