# Real Time Student Monitoring and Behaviour Analysis

Automated proctoring system using Computer Vision and Audio Processing.

## Setup
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Run
```bash
python -m src.main
```

## Place your files
- `models/keras_Model.h5` — trained Keras model
- `models/labels.txt` — class labels
- `data/question_paper.pdf`
- `data/answer_paper.pdf`