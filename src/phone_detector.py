import numpy as np
from src.utils import preprocess_frame

class PhoneDetector:
    def __init__(self, model_path="models/keras_Model.tflite", labels_path="models/labels.txt"):
        import tensorflow as tf
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.class_names = [line.strip() for line in open(labels_path, "r").readlines()]
        self.confidence_threshold = 0.995
        self.required_consecutive_frames = 10
        self.phone_streak = 0

    def detect(self, frame):
        image = preprocess_frame(frame)
        self.interpreter.set_tensor(self.input_details[0]['index'], image)
        self.interpreter.invoke()
        prediction = self.interpreter.get_tensor(self.output_details[0]['index'])

        index = np.argmax(prediction)
        confidence = float(prediction[0][index])
        label = self.class_names[index]

        

        is_phone = ("phone" in label.lower()) and ("no phone" not in label.lower()) and (confidence > self.confidence_threshold)

        if is_phone:
            self.phone_streak += 1
        else:
            self.phone_streak = 0

        detected = self.phone_streak >= self.required_consecutive_frames
        return detected, confidence
    
    