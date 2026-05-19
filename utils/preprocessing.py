import numpy as np
import tensorflow as tf

def preprocess_image(pil_image, target_size=(224, 224)):
    """
    Mengubah gambar PIL menjadi format tensor yang siap diumpankan ke ResNet50.
    """
    # 1. Resize gambar ke dimensi standard input ResNet50 (224x224)
    img_resized = pil_image.resize(target_size)
    
    # 2. Konversi gambar PIL ke Array NumPy
    img_array = tf.keras.utils.img_to_array(img_resized)
    
    # 3. Tambah dimensi batch (dari [224, 224, 3] menjadi [1, 224, 224, 3])
    img_array = np.expand_dims(img_array, axis=0)
    
    # 4. Terapkan fungsi standard normalisasi bawaan ResNet50 Keras (Caffe style)
    img_preprocessed = tf.keras.applications.resnet50.preprocess_input(img_array)
    
    return img_preprocessed