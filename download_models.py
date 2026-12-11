"""Run once: downloads the YuNet (detector) and SFace (recognizer) ONNX models."""
import urllib.request
from config import MODELS_DIR, DETECTOR_MODEL, RECOGNIZER_MODEL

BASE = "https://github.com/opencv/opencv_zoo/raw/main/models/"
FILES = {
    DETECTOR_MODEL: BASE + "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    RECOGNIZER_MODEL: BASE + "face_recognition_sface/face_recognition_sface_2021dec.onnx",
}

MODELS_DIR.mkdir(exist_ok=True)
for path, url in FILES.items():
    if path.exists():
        print("already have", path.name)
        continue
    print("downloading", path.name, "...")
    urllib.request.urlretrieve(url, path)
print("done")
