import json
import cv2
import numpy as np
import config


class FaceEngine:
    def __init__(self):
        self.detector = cv2.FaceDetectorYN.create(
            str(config.DETECTOR_MODEL), "", (320, 320), 0.8, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(str(config.RECOGNIZER_MODEL), "")
        self.db = self._load()          # name -> list of embeddings

    # ---------- database ----------
    def _load(self):
        if config.FACE_DB.exists():
            raw = json.loads(config.FACE_DB.read_text())
            return {n: [np.array(e, dtype=np.float32).reshape(1, -1) for e in embs]
                    for n, embs in raw.items()}
        return {}

    def save(self):
        config.DATA_DIR.mkdir(exist_ok=True)
        raw = {n: [e.flatten().tolist() for e in embs] for n, embs in self.db.items()}
        config.FACE_DB.write_text(json.dumps(raw))

    def add_person(self, name, embeddings):
        self.db.setdefault(name, []).extend(embeddings)
        self.save()

    def delete_person(self, name):
        removed = self.db.pop(name, None) is not None
        self.save()
        return removed

    # ---------- vision ----------
    def detect(self, frame):
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame)
        return [] if faces is None else list(faces)

    def embed(self, frame, face):
        aligned = self.recognizer.alignCrop(frame, face)
        return self.recognizer.feature(aligned)

    def identify(self, frame, face):
        """Returns (name or None, best_score)."""
        emb = self.embed(frame, face)
        best_name, best_score = None, -1.0
        for name, embs in self.db.items():
            for ref in embs:
                s = self.recognizer.match(emb, ref, cv2.FaceRecognizerSF_FR_COSINE)
                if s > best_score:
                    best_name, best_score = name, s
        if best_score >= config.MATCH_THRESHOLD:
            return best_name, best_score
        return None, best_score
