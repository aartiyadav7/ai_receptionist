from pathlib import Path

BASE = Path(__file__).parent
MODELS_DIR = BASE / "models"
DATA_DIR = BASE / "data"
DETECTOR_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
RECOGNIZER_MODEL = MODELS_DIR / "face_recognition_sface_2021dec.onnx"
FACE_DB = DATA_DIR / "faces.json"
VISIT_LOG = DATA_DIR / "visits.csv"

# --- Camera / recognition ---
CAMERA_INDEX = 0
MIN_FACE_SIZE = 90            # ignore faces smaller than this (px), i.e. people far away
MATCH_THRESHOLD = 0.40        # cosine similarity; SFace default is 0.363. Higher = stricter
CONFIRM_FRAMES = 6            # consecutive frames a known face must be seen before greeting
UNKNOWN_CONFIRM_FRAMES = 12   # stricter for strangers, avoids greeting flickers
GREET_COOLDOWN_SEC = 300      # don't re-greet the same person for 5 minutes

# --- Voice ---
TTS_RATE = 165
WHISPER_MODEL = "small"       # "base" is faster, "small"/"medium" are more accurate
LANGUAGE = "en"               # None = auto-detect (en / hi / kn ...)
LISTEN_TIMEOUT_SEC = 7        # how long to wait for the visitor to start speaking
MAX_TURNS = 5                 # max back-and-forth turns per visit

# --- Conversation ---
USE_LLM = False               # True = Claude answers anything rules don't cover
LLM_MODEL = "claude-haiku-5-5"   # needs ANTHROPIC_API_KEY in your environment
COMPANY_NAME = "Acme Corp"

# keyword (lowercase) -> display name. Edit for your office.
STAFF = {
    "hr": "the HR manager",
    "sharma": "Mr. Sharma",
    "priya": "Ms. Priya",
    "accounts": "the accounts team",
}
SLACK_WEBHOOK = ""            # optional: Slack incoming-webhook URL for staff alerts
