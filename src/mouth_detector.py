import numpy as np
from src.utils import euclidean_distance

class MouthDetector:
    UPPER_LIP = 13
    LOWER_LIP = 14
    LIP_THRESHOLD = 15

    def __init__(self):
        from mediapipe.python.solutions import face_mesh as fm
        self.face_mesh = fm.FaceMesh(
            static_image_mode=False,
            max_num_faces=3,
            refine_landmarks=True
        )

    def detect(self, rgb_frame, frame_width, frame_height):
        result = self.face_mesh.process(rgb_frame)
        mouth_open = False
        multiple_faces = False

        if result.multi_face_landmarks:
            if len(result.multi_face_landmarks) > 1:
                multiple_faces = True
                return mouth_open, multiple_faces

            for face_landmarks in result.multi_face_landmarks:
                upper = face_landmarks.landmark[self.UPPER_LIP]
                lower = face_landmarks.landmark[self.LOWER_LIP]
                upper_pt = (int(upper.x * frame_width), int(upper.y * frame_height))
                lower_pt = (int(lower.x * frame_width), int(lower.y * frame_height))
                if euclidean_distance(upper_pt, lower_pt) > self.LIP_THRESHOLD:
                    mouth_open = True

        return mouth_open, multiple_faces
