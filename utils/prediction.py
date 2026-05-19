import os
import tensorflow as tf
import numpy as np
import cv2

def load_optimal_threshold(file_path='threshold.txt'):
    """Membaca ambang batas hasil eksperimen Youden's Index."""
    if os.path.exists(file_path):
        with open(file_path, 'r') as f:
            return float(f.read().strip())
    return 0.3223 # Fallback value seandainya file tidak sengaja terhapus

def predict_pneumonia(processed_img, model, threshold):
    """Melakukan kalkulasi probabilitas dan pemetaan label klinis."""
    pred_probability = model.predict(processed_img, verbose=0)[0][0]
    is_positive = pred_probability >= threshold
    
    return {
        "probability": float(pred_probability),
        "is_positive": is_positive,
        "label": "TERINDIKASI PNEUMONIA (POSITIF)" if is_positive else "NORMAL / TIDAK TERINDIKASI"
    }

def generate_gradcam_heatmap(processed_img, model, last_conv_layer_name='conv5_block3_out'):
    """Menghitung peta gradien perbaikan fitur (Grad-CAM) dari layer terakhir."""
    base_model = model.get_layer('resnet50')
    last_conv_layer = base_model.get_layer(last_conv_layer_name)
    
    inner_grad_model = tf.keras.models.Model(
        inputs=[base_model.input],
        outputs=[last_conv_layer.output, base_model.output]
    )
    
    with tf.GradientTape() as tape:
        conv_outputs, base_outputs = inner_grad_model(processed_img)
        x = base_outputs
        start_passing = False
        for layer in model.layers:
            if start_passing:
                x = layer(x)
            if layer.name == 'resnet50':
                start_passing = True
        loss_value = x[:, 0]

    grads = tape.gradient(loss_value, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0)
    max_val = tf.reduce_max(heatmap)
    if max_val == 0: max_val = 1e-10
    heatmap = heatmap / max_val
    
    return heatmap.numpy()