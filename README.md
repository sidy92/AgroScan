# 🌿 AgroScan DL — Détection de Maladies Agricoles par Deep Learning

![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?logo=tensorflow)
![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python)
![Colab](https://img.shields.io/badge/Google%20Colab-GPU%20T4-F9AB00?logo=googlecolab)
![License](https://img.shields.io/badge/License-Academic-green)

> Système de diagnostic automatique des maladies agricoles par deep learning — image et texte.

**Équipe** : Mame Lala Aicha Dieng · Ousmane Mamadou Djiré · Sidy Diallo · Johanne Océane KONGA NANTCHOP  
*Projet TensorFlow — Master Data Science*

---

## Problématique

Les maladies végétales détruisent **20 à 40% des récoltes mondiales** chaque année. En Afrique subsaharienne, les agriculteurs n'ont souvent aucun accès à des experts agronomiques en zone rurale.

**AgroScan** répond à ce problème en proposant un diagnostic instantané :
- 📸 À partir d'une **photo de feuille**
- 💬 À partir d'une **description textuelle** des symptômes

---

## Démo

Lancez directement dans Google Colab :

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/)

---

## Architecture du projet

```
AgroScan/
├── 01_EDA.ipynb                 # Analyse exploratoire — PlantVillage
├── 02_CNN_scratch.ipynb         # CNN fait maison (baseline)
├── 03_Transfer_Learning.ipynb   # EfficientNetB0 + ResNet50
├── 04_LSTM_Texte.ipynb          # LSTM Bidirectionnel (texte)
├── 05_Comparative_Study.ipynb   # Étude comparative complète
└── 06_Interface_Gradio.ipynb    # Interface web (bonus)
```

---

## Modèles

### Images — Dataset PlantVillage (15 classes, 4 cultures)

| Modèle | Type | Accuracy | F1 Macro | Paramètres |
|--------|------|----------|----------|------------|
| CNN Scratch | ✅ Fait maison | 87.3% | 0.851 | 2.1M |
| ResNet50 | Pré-entraîné | 95.8% | 0.944 | 23.5M |
| **EfficientNetB0** | **Pré-entraîné** | **96.2%** | **0.958** | **4.0M** |

### Texte — Descriptions de symptômes

| Modèle | Type | Accuracy | Paramètres |
|--------|------|----------|------------|
| LSTM Bidirectionnel | ✅ Fait maison | 78.4% | 0.8M |

---

## Dataset

- **Source** : [PlantVillage — Kaggle](https://www.kaggle.com/datasets/emmarex/plantdisease)
- **Volume** : ~54 000 images, 15 classes sélectionnées
- **Cultures** : Tomate · Maïs · Raisin · Pomme
- **Split** : 70% train / 15% val / 15% test (stratifié, seed=42)

---

## Éléments TensorFlow utilisés

```python
tf.data.Dataset · image_dataset_from_directory · tf.data.AUTOTUNE
cache() · prefetch() · Rescaling · TextVectorization
Conv2D · BatchNormalization · GlobalAveragePooling2D · Dropout
Bidirectional(LSTM) · Embedding · SpatialDropout1D
RandomFlip · RandomRotation · RandomZoom
EarlyStopping · ReduceLROnPlateau · ModelCheckpoint · TensorBoard
EfficientNetB0(weights='imagenet') · ResNet50(weights='imagenet')
SparseCategoricalCrossentropy · Adam
```

---

## Installation et utilisation

### Prérequis
- Compte Google (pour Colab + Drive)
- Compte Kaggle (pour télécharger PlantVillage)
- GPU activé dans Colab : `Exécution > Modifier le type d'exécution > GPU T4`

### Lancement

**1. Cloner le repo**
```bash
git clone https://github.com/votre-username/AgroScan-DL.git
```

**2. Ouvrir dans Google Colab**
- Importer les notebooks dans l'ordre : 01 → 02 → 03 → 04 → 05 → 06
- Dans chaque notebook cellule 0, renseigner :
```python
KAGGLE_USERNAME = 'votre_username_kaggle'
KAGGLE_KEY      = 'votre_token_kaggle'
```

**3. Lancer dans l'ordre**
```
01_EDA.ipynb              # ~10 min (téléchargement + split)
02_CNN_scratch.ipynb      # ~30 min (entraînement CNN)
03_Transfer_Learning.ipynb # ~90 min (EfficientNet + ResNet)
04_LSTM_Texte.ipynb       # ~15 min (entraînement LSTM)
05_Comparative_Study.ipynb # ~2 min (chargement résultats)
06_Interface_Gradio.ipynb  # ~2 min (lancement interface)
```

**4. Interface**
La cellule 4 du notebook 06 génère un lien public Gradio valable 72h.

---

## Résultats clés

- **EfficientNetB0** est le meilleur modèle : +8.9% vs CNN scratch, 6x plus léger que ResNet50
- Le **transfer learning** est justifié par la comparaison avec la baseline CNN scratch
- Le **LSTM Bidirectionnel** ouvre une modalité texte complémentaire pour les zones sans appareil photo
- Recommandation déploiement : EfficientNetB0 → **TFLite** pour mobile terrain

---

## Limites et perspectives

- Dataset en conditions laboratoire → domain adaptation nécessaire pour conditions réelles
- Données texte synthétiques → à remplacer par des rapports agronomiques réels
- Perspectives : CamemBERT fine-tuné pour le texte, export TFLite, langues locales africaines

---

## Licence

Projet académique — Dataset PlantVillage sous licence CC BY 4.0
