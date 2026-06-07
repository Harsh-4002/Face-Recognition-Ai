

import cv2
import numpy as np
from insightface.app import FaceAnalysis

# -----------------------------
# LOAD MODEL (ONCE ONLY)
# -----------------------------
app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0, det_size=(640, 640))


# -----------------------------
# FACE EMBEDDING
# -----------------------------
def get_face_encoding(image_path):
    img = cv2.imread(image_path)

    if img is None:
        return None

    faces = app.get(img)

    if len(faces) == 0:
        return None

    face = max(faces, key=lambda f: f.det_score)

    return face.embedding.tolist()


# -----------------------------
# COSINE SIMILARITY
# -----------------------------
def cosine_similarity(v1, v2):
    v1 = np.array(v1)
    v2 = np.array(v2)

    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))


# -----------------------------
# COMPARE
# -----------------------------
def compare_faces(known_encoding, new_encoding, threshold=0.6):
    if known_encoding is None or new_encoding is None:
        return {
            "success": False,
            "message": "Missing encoding"
        }

    similarity = cosine_similarity(known_encoding, new_encoding)

    return {
        "success": True,
        "match": bool(similarity > threshold),
        "confidence": float(similarity),
        "threshold": threshold
    }