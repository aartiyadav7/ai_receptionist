"""
Enroll a person:   python enroll.py "Priya Sharma"
List people:       python enroll.py --list
Delete a person:   python enroll.py --delete "Priya Sharma"
Only enroll people who have given consent.
"""
import sys
import cv2
import config
from face_engine import FaceEngine

SAMPLES = 8


def main():
    engine = FaceEngine()
    if len(sys.argv) >= 2 and sys.argv[1] == "--list":
        for n, e in engine.db.items():
            print(f"{n}: {len(e)} samples")
        return
    if len(sys.argv) >= 3 and sys.argv[1] == "--delete":
        print("deleted" if engine.delete_person(sys.argv[2]) else "not found")
        return
    if len(sys.argv) < 2:
        print(__doc__)
        return

    name = sys.argv[1]
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    samples = []
    print(f"Enrolling {name}. Press SPACE to capture ({SAMPLES} needed), vary angle slightly. Q to quit.")
    while len(samples) < SAMPLES:
        ok, frame = cap.read()
        if not ok:
            break
        faces = engine.detect(frame)
        view = frame.copy()
        for f in faces:
            x, y, w, h = map(int, f[:4])
            cv2.rectangle(view, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(view, f"{name}: {len(samples)}/{SAMPLES}  (SPACE=capture)", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("Enroll", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" "):
            if len(faces) != 1:
                print("Need exactly one face in frame.")
                continue
            samples.append(engine.embed(frame, faces[0]))
            print(f"captured {len(samples)}/{SAMPLES}")
    cap.release()
    cv2.destroyAllWindows()
    if samples:
        engine.add_person(name, samples)
        print(f"Saved {len(samples)} samples for {name}.")


if __name__ == "__main__":
    main()
