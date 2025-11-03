"""
Script de préparation des données pour le projet IoT
Partie 5 - Prédiction des risques routiers
VERSION AMÉLIORÉE avec Start_Time et Weather_Condition
"""

import pandas as pd
import numpy as np
import os

print("=" * 60)
print("🚀 PRÉPARATION DES DONNÉES - PROJET IoT PARTIE 5")
print("=" * 60)

# ============================================
# ÉTAPE 1: CHARGEMENT DES DONNÉES
# ============================================
print("\n📂 ÉTAPE 1: Chargement du dataset...")

# Chemin vers votre fichier CSV
csv_path = '../data/US_Accidents_March23.csv'

# Vérifier que le fichier existe
if not os.path.exists(csv_path):
    print("❌ ERREUR: Le fichier n'existe pas!")
    print(f"   Recherché dans: {os.path.abspath(csv_path)}")
    exit(1)

print(f"✅ Fichier trouvé: {csv_path}")

# Colonnes nécessaires (avec Start_Time et Weather_Condition)
columns_needed = [
    'Temperature(F)', 
    'Humidity(%)', 
    'Start_Lat', 
    'Start_Lng', 
    'Start_Time',
    'Weather_Condition',
    'Severity'
]

print("⏳ Chargement en cours (peut prendre 1-2 minutes)...")

try:
    df = pd.read_csv(csv_path, usecols=columns_needed)
    print(f"✅ Dataset chargé avec succès!")
    print(f"   Nombre total d'enregistrements: {len(df):,}")
except Exception as e:
    print(f"❌ ERREUR lors du chargement: {e}")
    exit(1)

# ============================================
# ÉTAPE 2: NETTOYAGE DES DONNÉES
# ============================================
print("\n🧹 ÉTAPE 2: Nettoyage des données...")

print(f"   Avant nettoyage: {len(df):,} lignes")

# Supprimer les lignes avec des valeurs manquantes
df_clean = df.dropna()

print(f"   Après nettoyage: {len(df_clean):,} lignes")
print(f"   Lignes supprimées: {len(df) - len(df_clean):,}")

# ============================================
# ÉTAPE 3: ÉCHANTILLONNAGE
# ============================================
print("\n🎲 ÉTAPE 3: Échantillonnage des données...")

sample_size = 100000

if len(df_clean) > sample_size:
    df_sample = df_clean.sample(n=sample_size, random_state=42)
    print(f"✅ Échantillon de {sample_size:,} lignes créé")
else:
    df_sample = df_clean
    print(f"✅ Utilisation de toutes les données: {len(df_sample):,} lignes")

# ============================================
# ÉTAPE 4: TRANSFORMATION DES DONNÉES
# ============================================
print("\n🔄 ÉTAPE 4: Transformation des données...")

df_final = df_sample.copy()

# 1. Convertir température Fahrenheit → Celsius
df_final['Temperature'] = (df_final['Temperature(F)'] - 32) * 5/9
print("✅ Température convertie en Celsius")

# 2. Renommer Humidity
df_final['Humidity'] = df_final['Humidity(%)']

# 3. Renommer Latitude et Longitude
df_final['Latitude'] = df_final['Start_Lat']
df_final['Longitude'] = df_final['Start_Lng']

# 4. Extraire les informations temporelles de Start_Time
print("⏰ Extraction des informations temporelles...")
df_final['Start_Time'] = pd.to_datetime(df_final['Start_Time'], format='mixed')
df_final['Hour'] = df_final['Start_Time'].dt.hour
df_final['DayOfWeek'] = df_final['Start_Time'].dt.dayofweek  # 0=Lundi, 6=Dimanche
df_final['Month'] = df_final['Start_Time'].dt.month
print("✅ Heure, jour de la semaine et mois extraits")

# 5. Transformer Weather_Condition en catégories numériques
print("🌤️ Traitement des conditions météo...")
# Regrouper les conditions météo similaires
weather_mapping = {
    'Clear': 0,
    'Cloudy': 1, 'Overcast': 1, 'Mostly Cloudy': 1, 'Partly Cloudy': 1,
    'Rain': 2, 'Light Rain': 2, 'Heavy Rain': 2, 'Drizzle': 2,
    'Snow': 3, 'Light Snow': 3, 'Heavy Snow': 3,
    'Fog': 4, 'Haze': 4, 'Mist': 4,
    'Thunderstorm': 5, 'T-Storm': 5
}

# Appliquer le mapping (si condition inconnue → 6)
df_final['Weather_Code'] = df_final['Weather_Condition'].map(weather_mapping).fillna(6).astype(int)
print("✅ Conditions météo encodées")

# 6. Créer la variable cible (risk_level)
df_final['risk_level'] = (df_final['Severity'] >= 3).astype(int)
print("✅ Variable cible 'risk_level' créée")

# 7. Sélectionner les colonnes finales
df_final = df_final[[
    'Temperature', 
    'Humidity', 
    'Latitude', 
    'Longitude',
    'Hour',
    'DayOfWeek',
    'Month',
    'Weather_Code',
    'risk_level'
]]

# ============================================
# ÉTAPE 5: ANALYSE DES DONNÉES
# ============================================
print("\n📊 ÉTAPE 5: Analyse des données préparées...")

print("\n📈 Statistiques descriptives:")
print(df_final.describe())

print("\n🎯 Distribution des risques:")
risk_counts = df_final['risk_level'].value_counts()
print(f"   Risque Faible (0): {risk_counts[0]:,} ({risk_counts[0]/len(df_final)*100:.1f}%)")
print(f"   Risque Élevé (1):  {risk_counts[1]:,} ({risk_counts[1]/len(df_final)*100:.1f}%)")

print("\n⏰ Distribution par heure de la journée:")
print(df_final['Hour'].value_counts().sort_index().head(10))

print("\n📅 Distribution par jour de la semaine:")
jours = ['Lundi', 'Mardi', 'Mercredi', 'Jeudi', 'Vendredi', 'Samedi', 'Dimanche']
for day, count in df_final['DayOfWeek'].value_counts().sort_index().items():
    print(f"   {jours[day]}: {count:,}")

# ============================================
# ÉTAPE 6: SAUVEGARDE
# ============================================
print("\n💾 ÉTAPE 6: Sauvegarde des données...")

output_path = '../data/training_data.csv'
df_final.to_csv(output_path, index=False)

print(f"✅ Données sauvegardées dans: {output_path}")
print(f"   Taille du fichier: {os.path.getsize(output_path) / 1024 / 1024:.2f} MB")

# ============================================
# RÉSUMÉ FINAL
# ============================================
print("\n" + "=" * 60)
print("✅ PRÉPARATION TERMINÉE AVEC SUCCÈS!")
print("=" * 60)
print(f"\n📊 Résumé:")
print(f"   • Enregistrements totaux: {len(df_final):,}")
print(f"   • Features (entrées): 8")
print(f"     - Temperature, Humidity, Latitude, Longitude")
print(f"     - Hour, DayOfWeek, Month, Weather_Code")
print(f"   • Target (sortie): 1 (risk_level)")
print(f"   • Fichier créé: training_data.csv")
print(f"\n🚀 Prochaine étape: Entraîner le modèle avec train_model.py")
print("=" * 60)