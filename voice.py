import queue
import threading
import numpy as np
import config

SR = 16000


class Speaker:
    """Text-to-speech on its own thread so video never freezes."""

    def __init__(self):
        self.q = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self):
        import pyttsx3
        engine = pyttsx3.init()          # create in the worker thread
        engine.setProperty("rate", config.TTS_RATE)
        while True:
            text, done = self.q.get()
            try:
                engine.say(text)
                engine.runAndWait()
            finally:
                done.set()

    def say(self, text, wait=True):
        print(f"[ROBOT] {text}")
        done = threading.Event()
        self.q.put((text, done))
        if wait:
            done.wait()


class Listener:
    """Mic capture with a simple energy-based VAD + faster-whisper transcription."""

    def __init__(self):
        from faster_whisper import WhisperModel
        print("Loading speech model...")
        self.model = WhisperModel(config.WHISPER_MODEL, compute_type="int8")

    def listen(self, timeout=None, end_silence=1.0, max_len=15):
        import sounddevice as sd
        timeout = timeout or config.LISTEN_TIMEOUT_SEC
        chunk = int(SR * 0.03)
        frames, started, silent, waited = [], False, 0.0, 0.0

        with sd.InputStream(samplerate=SR, channels=1, dtype="int16", blocksize=chunk) as s:
            # calibrate ambient noise for 0.4s
            amb = [np.sqrt(np.mean(s.read(chunk)[0].astype(np.float32) ** 2)) for _ in range(13)]
            threshold = max(250.0, float(np.mean(amb)) * 3)
            while True:
                data, _ = s.read(chunk)
                rms = np.sqrt(np.mean(data.astype(np.float32) ** 2))
                if rms > threshold:
                    started, silent = True, 0.0
                if started:
                    frames.append(data.copy())
                    if rms <= threshold:
                        silent += 0.03
                    if silent >= end_silence or len(frames) * 0.03 >= max_len:
                        break
                else:
                    waited += 0.03
                    if waited >= timeout:
                        return ""
        audio = np.concatenate(frames).flatten().astype(np.float32) / 32768.0
        segs, _ = self.model.transcribe(audio, language=config.LANGUAGE,
                                        vad_filter=True, beam_size=1)
        text = " ".join(sg.text.strip() for sg in segs).strip()
        print(f"[VISITOR] {text}")
        return text
