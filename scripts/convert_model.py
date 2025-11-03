import tensorflow as tf
import tensorflowjs
import os

print("🔄 Conversion en cours...")

# --- 1️⃣ Chemin du modèle Keras (.h5)
# D’après ton arborescence, il est dans : tfjs_model/model.h5
model_path = os.path.join(os.path.dirname(__file__), '../tfjs_model/model.h5')

# --- 2️⃣ Dossier de sortie pour le modèle converti
output_dir = os.path.join(os.path.dirname(__file__), '../tfjs_model_converted')

# --- 3️⃣ Charger le modèle Keras
model = tf.keras.models.load_model(model_path)

# --- 4️⃣ Conversion vers TensorFlow.js
tensorflowjs.converters.save_keras_model(model, output_dir)

print(f"✅ Conversion terminée avec succès ! Le modèle est disponible dans : {output_dir}")
