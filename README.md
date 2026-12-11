# Interactive AI Receptionist

Face detection + recognition (OpenCV YuNet/SFace) -> spoken greeting by name (pyttsx3)
-> voice conversation (faster-whisper + rules, optional Claude fallback) -> staff notification + visit log.

## Setup
    python -m venv venv && venv\Scripts\activate      (Windows)   |   source venv/bin/activate (Mac/Linux)
    pip install -r requirements.txt
    python download_models.py

## Use
    python enroll.py "Priya Sharma"     # SPACE to capture 8 samples (get consent first)
    python enroll.py --list
    python main.py                      # Q to quit

## Tuning (config.py)
- Strangers matched as known people -> raise MATCH_THRESHOLD (0.45-0.5)
- Known people not recognized -> lower it (0.35) or re-enroll in the real lighting
- Edit STAFF with your real people/departments
- USE_LLM = True + set ANTHROPIC_API_KEY for open-ended answers

## Data
data/faces.json holds face embeddings only (no photos). data/visits.csv is the visit log.
Delete someone with: python enroll.py --delete "Name"

Never commit `data/` or your virtual environment. Face embeddings and visit logs are generated locally and are excluded by `.gitignore`.

## GitHub setup
1. Create an empty GitHub repository.
2. In this project folder:
   `git init`
   `git add .`
   `git commit -m "Initial commit"`
   `git branch -M main`
   `git remote add origin https://github.com/<username>/<repository>.git`
   `git push -u origin main`

Before running on your laptop, clone the repository, create `venv`, install `requirements.txt`, download the models, and enroll users locally.
