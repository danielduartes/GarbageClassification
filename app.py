import gradio as gr
import tensorflow as tf
import numpy as np

# Carrega o modelo
model = tf.keras.models.load_model('models/garbage_classifier.keras')

class_names = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

def classify_garbage(image):
    # Redimensiona e preprocessa a imagem
    image = tf.image.resize(image, (224, 224))
    image = tf.expand_dims(image, axis=0)  # adiciona dimensão do batch

    # Faz a previsão
    predictions = model.predict(image, verbose=0)
    probabilities = predictions[0]

    # Monta o dicionário de resultados
    return {class_names[i]: float(probabilities[i]) for i in range(len(class_names))}

# Interface Gradio
demo = gr.Interface(
    fn=classify_garbage,
    inputs=gr.Image(),
    outputs=gr.Label(num_top_classes=6),
    title='♻️ Classificador de Lixo Reciclável',
    description='Envie uma foto do lixo e o modelo vai identificar a categoria!'
)

demo.launch()