import csv
import json
import urllib.request
from datetime import datetime
import config


def log_visit(name, event, detail=""):
    config.DATA_DIR.mkdir(exist_ok=True)
    new = not config.VISIT_LOG.exists()
    with open(config.VISIT_LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "name", "event", "detail"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), name or "Unknown", event, detail])


def notify_staff(message):
    print(f"[NOTIFY] {message}")
    if config.SLACK_WEBHOOK:
        try:
            req = urllib.request.Request(
                config.SLACK_WEBHOOK, json.dumps({"text": message}).encode(),
                {"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=5)
        except Exception as e:
            print("Slack notify failed:", e)
