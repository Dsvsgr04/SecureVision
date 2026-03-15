import speech_recognition as sr
import PyPDF2

def read_pdf(pdf_path):
    with open(pdf_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        text = "".join([page.extract_text() for page in reader.pages])
    return text.lower()

def record_and_transcribe(duration=10):
    recognizer = sr.Recognizer()
    with sr.Microphone() as source:
        print("Recording audio...")
        recognizer.adjust_for_ambient_noise(source)
        audio = recognizer.record(source, duration=duration)
    print("Transcribing...")
    try:
        return recognizer.recognize_google(audio).lower()
    except sr.UnknownValueError:
        return "could not understand audio"
    except sr.RequestError:
        return "request error - check internet"

def check_matching_words(pdf_text_1, pdf_text_2, spoken_text):
    words_1 = set(pdf_text_1.split())
    words_2 = set(pdf_text_2.split())
    spoken = set(spoken_text.split())
    matches = (words_1 | words_2) & spoken
    if matches:
        return f"Matched words: {matches}"
    return "No matching words found"