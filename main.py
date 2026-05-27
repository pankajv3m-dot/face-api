from fastapi import FastAPI, UploadFile, File
import os
import cv2
import numpy as np
from deepface import DeepFace

app = FastAPI()

DB = "faces"
TEMP = "temp"

os.makedirs(DB, exist_ok=True)
os.makedirs(TEMP, exist_ok=True)


# -----------------------
# REGISTER FACE
# -----------------------
@app.post("/register")
async def register(name: str, file: UploadFile = File(...)):
    try:
        path = f"{TEMP}/temp.jpg"

        with open(path, "wb") as f:
            f.write(await file.read())

        embedding = DeepFace.represent(
            img_path=path,
            model_name="Facenet",
            enforce_detection=False
        )[0]["embedding"]

        # check duplicate
        for f in os.listdir(DB):
            stored = np.load(os.path.join(DB, f))

            dist = np.linalg.norm(np.array(stored) - np.array(embedding))

            if dist < 10:
                return {
                    "status": "duplicate",
                    "message": "Face already exists",
                    "match": f.replace(".npy", "")
                }

        np.save(f"{DB}/{name}.npy", embedding)

        return {"status": "success", "message": "Face registered"}

    except Exception as e:
        return {"error": str(e)}


# -----------------------
# MATCH FACE
# -----------------------
@app.post("/match")
async def match(file: UploadFile = File(...)):
    try:
        path = f"{TEMP}/temp.jpg"

        with open(path, "wb") as f:
            f.write(await file.read())

        embedding = DeepFace.represent(
            img_path=path,
            model_name="Facenet",
            enforce_detection=False
        )[0]["embedding"]

        best = "Unknown"
        min_dist = 999

        for f in os.listdir(DB):
            stored = np.load(os.path.join(DB, f))

            dist = np.linalg.norm(np.array(stored) - np.array(embedding))

            if dist < min_dist:
                min_dist = dist
                best = f.replace(".npy", "")

        if min_dist < 10:
            return {"match": best, "distance": float(min_dist)}

        return {"match": "Unknown", "distance": float(min_dist)}

    except Exception as e:
        return {"error": str(e)}