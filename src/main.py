import cv2
from datetime import datetime
from src.phone_detector import PhoneDetector
from src.mouth_detector import MouthDetector
from src.audio_processor import record_and_transcribe
from src.logger import log_to_csv

def run():
    phone_detector = PhoneDetector()
    mouth_detector = MouthDetector()
    camera = cv2.VideoCapture(0)

    phone_detected = False
    mouth_open = False
    multiple_faces = False
    confidence_score = 0.0
    speech_content = "N/A"

    while True:
        ret, frame = camera.read()
        if not ret:
            break

        cv2.imshow("Proctoring Test", frame)
        key = cv2.waitKey(1) & 0xFF

        phone_detected, confidence_score = phone_detector.detect(frame)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = frame.shape
        mouth_open, multiple_faces = mouth_detector.detect(rgb_frame, w, h)

        if phone_detected or mouth_open or multiple_faces:
            break

        if key == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()

    cheating_reason = ""
    if phone_detected:
        cheating_reason = "Phone detected"
    elif mouth_open:
        cheating_reason = "Mouth opened"
        speech_content = record_and_transcribe(duration=5)
    elif multiple_faces:
        cheating_reason = "Multiple faces detected"

    now = datetime.now()
    data_row = [
        now.strftime("%Y-%m-%d"),
        now.strftime("%H:%M:%S"),
        "Yes" if cheating_reason else "No",
        cheating_reason,
        speech_content,
        "Open" if mouth_open else "Closed",
        "Yes" if phone_detected else "No",
        "Yes" if multiple_faces else "No",
        round(confidence_score, 4),
    ]

    log_to_csv(data_row)

    if phone_detected:
        print("Result: Phone detected")
    elif mouth_open:
        print("Result: Mouth opened")
        print("Speech:", speech_content)
    elif multiple_faces:
        print("Result: Multiple faces detected")
    else:
        print("Result: No cheating detected")

    print("Detection complete.")

if __name__ == "__main__":
    run()