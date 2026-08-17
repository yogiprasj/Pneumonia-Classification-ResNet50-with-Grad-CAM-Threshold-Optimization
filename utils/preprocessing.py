import numpy as np
import tensorflow as tf

def preprocess_image(pil_image, target_size=(224, 224)):

    pil_image = pil_image.convert("RGB")

    img_resized = pil_image.resize(target_size)

    img_array = tf.keras.utils.img_to_array(img_resized)

    img_array = np.expand_dims(img_array, axis=0)

    img_preprocessed = tf.keras.applications.resnet50.preprocess_input(
        img_array
    )

    return img_preprocessed