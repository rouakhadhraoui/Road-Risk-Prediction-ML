"""
Script d'entraînement du modèle ML pour la prédiction des risques
Partie 5 - Projet IoT Véhicules Connectés
VERSION AMÉLIORÉE avec 8 features
"""

import pandas as pd
import numpy as np
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import tensorflow as tf
from tensorflow import keras

print("=" * 70)
print("🤖 ENTRAÎNEMENT DU MODÈLE ML - PARTIE 5")
print("=" * 70)

# ============================================
# ÉTAPE 1: CHARGEMENT DES DONNÉES
# ============================================
print("\n📂 ÉTAPE 1: Chargement des données d'entraînement...")

data_path = '../data/training_data.csv'

if not os.path.exists(data_path):
    print("❌ ERREUR: Le fichier training_data.csv n'existe pas!")
    print("\n💡 Solution: Exécutez d'abord prepare_data.py")
    exit(1)

df = pd.read_csv(data_path)
print(f"✅ Données chargées: {len(df):,} enregistrements")
print(f"   Colonnes: {list(df.columns)}")

# Séparer features (X) et target (y)
feature_columns = ['Temperature', 'Humidity', 'Latitude', 'Longitude', 
                   'Hour', 'DayOfWeek', 'Month', 'Weather_Code']
X = df[feature_columns]
y = df['risk_level']

print(f"\n📊 Distribution des classes:")
print(f"   Classe 0 (Risque Faible): {sum(y == 0):,} ({sum(y == 0)/len(y)*100:.1f}%)")
print(f"   Classe 1 (Risque Élevé):  {sum(y == 1):,} ({sum(y == 1)/len(y)*100:.1f}%)")

# ============================================
# ÉTAPE 2: DIVISION DES DONNÉES
# ============================================
print("\n✂️ ÉTAPE 2: Division des données (80% train, 20% test)...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42,
    stratify=y
)

print(f"✅ Données d'entraînement: {len(X_train):,} exemples")
print(f"✅ Données de test: {len(X_test):,} exemples")

# ============================================
# ÉTAPE 3: NORMALISATION
# ============================================
print("\n📏 ÉTAPE 3: Normalisation des données...")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("✅ Normalisation effectuée (moyenne=0, écart-type=1)")

# ============================================
# ÉTAPE 4: ENTRAÎNEMENT DU RANDOM FOREST
# ============================================
print("\n🌲 ÉTAPE 4: Entraînement du Random Forest...")
print("⏳ Cela peut prendre 30 secondes à 2 minutes...")

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42,
    n_jobs=-1,
    verbose=1
)

rf_model.fit(X_train_scaled, y_train)
print("✅ Random Forest entraîné!")

# ============================================
# ÉTAPE 5: ÉVALUATION DU MODÈLE
# ============================================
print("\n📊 ÉTAPE 5: Évaluation des performances...")

y_pred = rf_model.predict(X_test_scaled)
y_pred_proba = rf_model.predict_proba(X_test_scaled)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
print(f"\n🎯 Accuracy (Précision): {accuracy*100:.2f}%")

cm = confusion_matrix(y_test, y_pred)
print(f"\n📋 Matrice de confusion:")
print(f"                 Prédit: Faible  |  Prédit: Élevé")
print(f"Réel: Faible     {cm[0][0]:>8,}      |    {cm[0][1]:>8,}")
print(f"Réel: Élevé      {cm[1][0]:>8,}      |    {cm[1][1]:>8,}")

print(f"\n📈 Rapport de classification:")
print(classification_report(y_test, y_pred, 
                          target_names=['Risque Faible', 'Risque Élevé']))

print(f"\n🔍 Importance des features:")
feature_importance = pd.DataFrame({
    'Feature': feature_columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

for idx, row in feature_importance.iterrows():
    bar = '█' * int(row['Importance']*50)
    print(f"   {row['Feature']:15} : {row['Importance']:.4f} {bar}")

# ============================================
# ÉTAPE 6: CRÉATION DU MODÈLE KERAS
# ============================================
print("\n🧠 ÉTAPE 6: Création du modèle Keras (pour le web)...")

keras_model = keras.Sequential([
    keras.layers.Dense(64, activation='relu', input_shape=(8,)),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(16, activation='relu'),
    keras.layers.Dense(1, activation='sigmoid')
])

keras_model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("✅ Modèle Keras créé")

# ============================================
# ÉTAPE 7: ENTRAÎNEMENT DU MODÈLE KERAS
# ============================================
print("\n🏋️ ÉTAPE 7: Entraînement du modèle Keras...")
print("⏳ Cela va prendre 1-3 minutes...")

history = keras_model.fit(
    X_train_scaled,
    y_train,
    epochs=30,
    batch_size=128,
    validation_split=0.2,
    verbose=1
)

print("✅ Modèle Keras entraîné!")

keras_pred = (keras_model.predict(X_test_scaled) > 0.5).astype(int).flatten()
keras_accuracy = accuracy_score(y_test, keras_pred)
print(f"\n🎯 Accuracy du modèle Keras: {keras_accuracy*100:.2f}%")

# ============================================
# ÉTAPE 8: SAUVEGARDE AU FORMAT TENSORFLOW
# ============================================
print("\n💾 ÉTAPE 8: Sauvegarde du modèle...")

output_dir = '../tfjs_model'
os.makedirs(output_dir, exist_ok=True)

# Sauvegarder le modèle Keras au format TensorFlow
keras_model.save(os.path.join(output_dir, 'model.h5'))
print(f"✅ Modèle sauvegardé: {output_dir}/model.h5")

# ============================================
# ÉTAPE 9: SAUVEGARDE DES PARAMÈTRES
# ============================================
print("\n📝 ÉTAPE 9: Sauvegarde des paramètres...")

# Paramètres du scaler
scaler_params = {
    'mean': scaler.mean_.tolist(),
    'scale': scaler.scale_.tolist(),
    'feature_names': feature_columns
}

scaler_path = os.path.join(output_dir, 'scaler_params.json')
with open(scaler_path, 'w') as f:
    json.dump(scaler_params, f, indent=2)

print(f"✅ Paramètres sauvegardés: {scaler_path}")

# Sauvegarder les poids du modèle au format JSON (pour le web)
weights_data = []
for layer in keras_model.layers:
    layer_weights = layer.get_weights()
    if len(layer_weights) > 0:
        weights_data.append({
            'weights': layer_weights[0].tolist(),
            'bias': layer_weights[1].tolist() if len(layer_weights) > 1 else []
        })

weights_path = os.path.join(output_dir, 'model_weights.json')
with open(weights_path, 'w') as f:
    json.dump(weights_data, f)

print(f"✅ Poids sauvegardés: {weights_path}")

# ============================================
# ÉTAPE 10: TEST DU MODÈLE
# ============================================
print("\n🧪 ÉTAPE 10: Test avec des données d'exemple...")

test_cases = [
    {
        'name': 'Conditions normales - Après-midi',
        'data': [20, 50, 40.7128, -74.0060, 14, 2, 6, 0],  # NYC, mercredi 14h, clair
        'expected': 'Risque Faible'
    },
    {
        'name': 'Rush hour du matin - Pluie',
        'data': [15, 75, 34.0522, -118.2437, 7, 4, 1, 2],  # LA, vendredi 7h, pluie
        'expected': 'Risque Élevé'
    },
    {
        'name': 'Nuit - Neige',
        'data': [0, 80, 41.8781, -87.6298, 23, 5, 12, 3],  # Chicago, samedi 23h, neige
        'expected': 'Risque Élevé'
    }
]

print("\n📋 Tests de prédiction:")
for test in test_cases:
    test_normalized = (test['data'] - scaler.mean_) / scaler.scale_
    pred_proba = keras_model.predict(test_normalized.reshape(1, -1), verbose=0)[0][0]
    pred_class = 'Risque Élevé' if pred_proba > 0.5 else 'Risque Faible'
    
    print(f"\n   {test['name']}:")
    print(f"      Conditions: Temp={test['data'][0]}°C, Hum={test['data'][1]}%, Heure={test['data'][4]}h")
    print(f"      Prédiction: {pred_class} (probabilité: {pred_proba*100:.1f}%)")
    print(f"      Attendu: {test['expected']}")

# ============================================
# RÉSUMÉ FINAL
# ============================================
print("\n" + "=" * 70)
print("✅ ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS!")
print("=" * 70)

print(f"\n📊 Résumé des performances:")
print(f"   • Accuracy Random Forest: {accuracy*100:.2f}%")
print(f"   • Accuracy Keras: {keras_accuracy*100:.2f}%")
print(f"   • Features utilisées: {len(feature_columns)}")
print(f"   • Exemples d'entraînement: {len(X_train):,}")

print(f"\n📁 Fichiers générés:")
print(f"   ✅ {output_dir}/model.h5")
print(f"   ✅ {output_dir}/scaler_params.json")
print(f"   ✅ {output_dir}/model_weights.json")

print(f"\n🚀 Prochaine étape:")
print(f"   • Créer la page HTML pour l'intégration web")

print("=" * 70)