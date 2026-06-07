import face_recognition
import numpy as np


def get_face_encoding(image_path):
    image=face_recognition.load_image_file(image_path)
    encodings=face_recognition.face_encodings(image)
    if len(encodings)==0:
        return None
    return  encodings[0].tolist()


def compare_faces(known_encoding, new_encoding):
    known=np.array(known_encoding)
    new=np.array(new_encoding)
    results=face_recognition.compare_faces([known],new)
    distance=face_recognition.face_distance([known],new)[0]
    return {

        "match":bool(results[0]),
        "confidence":float(1-distance)
    }