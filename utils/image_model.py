from tensorflow.keras.models import load_model # type: ignore
from tensorflow.keras.preprocessing import image # type: ignore
import numpy as np
import os

# Load model once
model_path = os.path.join("model", "mosquito_image_model.h5")
image_model = load_model(model_path)

class_names = ["Clean_Area", "Stagment_Water", "Vegetation"]

def predict_image(img_path):
    img = image.load_img(img_path, target_size=(128, 128))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = image_model.predict(img_array)
    predicted_class = prediction.argmax(axis=1)[0]
    return class_names[predicted_class]