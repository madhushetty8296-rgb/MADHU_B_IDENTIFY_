from tensorflow.keras.models import load_model

MODEL_PATH = "models/emotion_model.h5"

model = load_model(MODEL_PATH)
