import csv
from datetime import datetime

LOG_FILE = "logs/cheating_log.csv"
HEADERS = ["Date", "Time", "Cheating Detected", "Cheating Reason",
           "Speech Content", "Mouth Status", "Device Detected",
           "Multiple Faces Detected", "Confidence Score"]

def log_to_csv(data):
    import os
    os.makedirs("logs", exist_ok=True)
    file_exists = os.path.isfile(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(HEADERS)
        writer.writerow(data)
    print(f"Logged to {LOG_FILE}")