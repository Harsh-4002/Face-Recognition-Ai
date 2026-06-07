# 🧠 Face Recognition API (FastAPI + ArcFace)

A simple Face Recognition system using **FastAPI + InsightFace (ArcFace)** for identity verification.  
Used for delivery/identity matching use cases.

---

## 🚀 Tech Stack
- FastAPI
- InsightFace (ArcFace - buffalo_l)
- OpenCV
- Cosine Similarity

---

## ⚙️ Features
- Face registration (3 angles)
- Face verification
- Embedding-based matching
- API key security (production)
- Demo mode for testing

---

## 🌐 API Endpoints
POST /register-face


Uploads:
- front image
- left image
- right image

---

### 🔍 Verify Face

POST /verify-face


Input:
- image file
- stored_encodings (JSON)

---

## 🧠 Model Used

InsightFace (ArcFace - buffalo_l)

API_KEY=your_key


http://127.0.0.1:8000/docs reenabling the docs paths