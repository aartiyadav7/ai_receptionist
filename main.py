"""Run the receptionist:  python main.py      (press Q in the video window to quit)"""
import threading
import time
from collections import defaultdict
from datetime import datetime

import cv2
import config
from brain import Brain
from face_engine import FaceEngine
from notify import log_visit, notify_staff
from voice import Listener, Speaker

UNKNOWN = "__unknown__"


def greeting(name):
    h = datetime.now().hour
    part = "Good morning" if h < 12 else "Good afternoon" if h < 17 else "Good evening"
    if name:
        return f"{part}, {name}, welcome back. How can I help you today?"
    return f"{part}! Welcome to {config.COMPANY_NAME}. How can I help you today?"


def converse(name, speaker, listener, brain, busy):
    try:
        brain.reset()
        log_visit(name, "arrived")
        speaker.say(greeting(name))               # blocks, so the mic never hears the robot
        fails = 0
        for _ in range(config.MAX_TURNS):
            text = listener.listen()
            if not text:
                fails += 1
                if fails >= 2:
                    speaker.say("Sorry, I didn't catch that. I'll let someone know you're here.")
                    notify_staff(f"{name or 'A visitor'} is at reception and needs attention.")
                    log_visit(name, "no_speech")
                    break
                speaker.say("I'm listening, please go ahead.")
                continue
            fails = 0
            reply = brain.respond(name, text)
            log_visit(name, "said", text)
            if reply.notify:
                notify_staff(reply.notify)
                log_visit(name, "notified", reply.notify)
            speaker.say(reply.text)
            if reply.end:
                break
    except Exception as e:
        print("Conversation error:", e)
    finally:
        busy.clear()


def main():
    engine = FaceEngine()
    if not engine.db:
        print("No one enrolled yet. Run: python enroll.py \"Your Name\"  (strangers will still be greeted)")
    speaker, brain = Speaker(), Brain()
    listener = Listener()

    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    last_greeted, streak = {}, defaultdict(int)
    busy = threading.Event()
    print("Receptionist running. Press Q to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        seen = set()
        for f in engine.detect(frame):
            x, y, w, h = map(int, f[:4])
            if w < config.MIN_FACE_SIZE:
                continue
            name, score = engine.identify(frame, f)
            key = name or UNKNOWN
            seen.add(key)
            streak[key] += 1

            color = (0, 200, 0) if name else (0, 165, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{name or 'Unknown'} ({score:.2f})", (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            need = config.CONFIRM_FRAMES if name else config.UNKNOWN_CONFIRM_FRAMES
            cooled = time.time() - last_greeted.get(key, 0) > config.GREET_COOLDOWN_SEC
            if streak[key] >= need and cooled and not busy.is_set():
                last_greeted[key] = time.time()
                busy.set()
                threading.Thread(target=converse, args=(name, speaker, listener, brain, busy),
                                 daemon=True).start()

        for k in list(streak):
            if k not in seen:
                streak[k] = 0

        if busy.is_set():
            cv2.putText(frame, "Talking...", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.imshow("AI Receptionist", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
