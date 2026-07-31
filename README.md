<div align="center">

# 🔍 Système Intelligent de Détection de Défauts d'Objets par Vision Artificielle

### *Détection d'objets avec YOLO11n + Détection d'anomalies avec Autoencodeur Convolutif*

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![YOLO11](https://img.shields.io/badge/YOLO-11n-00FFFF.svg)](https://docs.ultralytics.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8+-5C3EE8.svg?logo=opencv&logoColor=white)](https://opencv.org/)
[![Raspberry Pi](https://img.shields.io/badge/Raspberry%20Pi-3-A22846.svg?logo=raspberrypi&logoColor=white)](https://www.raspberrypi.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Projet de Fin d'Année — ENET'Com Sfax, Université de Sfax**

*Soutenu le 22 Avril 2026*

</div>

---

## 📑 Table des matières

- [Aperçu du projet](#-aperçu-du-projet)
- [Problématique](#-problématique)
- [Architecture du système](#-architecture-du-système)
- [Technologies utilisées](#-technologies-utilisées)
- [Structure du dépôt](#-structure-du-dépôt)
- [Installation](#-installation)
- [Utilisation](#-utilisation)
- [Dataset](#-dataset)
- [Entraînement](#-entraînement)
- [Résultats](#-résultats)
- [Déploiement sur Raspberry Pi](#-déploiement-sur-raspberry-pi)
- [Limites et perspectives](#-limites-et-perspectives)
- [Auteurs](#-auteurs)

---

## 🎯 Aperçu du projet

Ce projet propose un **système de vision artificielle en deux étages** capable non seulement de **détecter et localiser** des objets en temps réel, mais aussi d'**analyser leur état** afin de déterminer s'ils présentent un défaut.

Contrairement aux approches classiques qui se contentent d'identifier la présence d'un objet, notre système répond à deux questions successives :

| Question | Modèle | Sortie |
|:---|:---|:---|
| **Où est l'objet et de quel type est-il ?** | YOLO11n | Bounding box + classe + confiance |
| **Cet objet est-il conforme ou défectueux ?** | Autoencodeur convolutif | NORMAL / ANOMALIE + erreur MSE |

L'ensemble fonctionne en **temps réel sur flux caméra** et a été déployé sur une plateforme embarquée **Raspberry Pi 3 + Camera Module V2**.

---

## ❗ Problématique

Dans un contexte industriel, l'inspection visuelle est encore largement manuelle. Lorsqu'un opérateur commet une erreur d'appréciation, les conséquences sont directes :

- 📉 **Pertes financières** dues aux produits défectueux non détectés
- 😕 **Retours clients** et dégradation de l'image de marque
- ⏱️ **Difficultés à respecter les délais** de production

De plus, la détection d'anomalies pose un défi particulier : **les défauts sont rares par nature**. Il est souvent impossible de constituer un dataset équilibré de produits défectueux. C'est précisément pour cette raison que nous avons opté pour une approche **non supervisée** basée sur l'autoencodeur, qui n'apprend **que sur les objets normaux**.

---

## 🏗️ Architecture du système

```
┌──────────┐    ┌───────────┐    ┌────────┐    ┌───────────────┐    ┌──────────┐
│  CAMÉRA  │ ─► │  YOLO11n  │ ─► │  CROP  │ ─► │  AUTOENCODEUR │ ─► │ RÉSULTAT │
└──────────┘    └───────────┘    └────────┘    └───────────────┘    └──────────┘
     │                │               │                │                  │
  Flux vidéo    Localisation     Extraction     Reconstruction      NORMAL ✅
  temps réel    + classe         de la zone     + erreur MSE        ANOMALIE ⚠️
                + confiance      de l'objet
```

### Étage 1 — Détection d'objets (YOLO11n)

Le modèle analyse chaque frame et retourne pour chaque objet détecté :

1. **Localisation** — coordonnées de la bounding box `(x1, y1, x2, y2)`
2. **Identification** — classe prédite parmi les 4 classes du projet
3. **Évaluation** — score de confiance de la détection

Chaque objet reçoit un **numéro unique** (`#1`, `#2`, `#3`…) permettant à l'utilisateur de sélectionner précisément celui à inspecter, même lorsque plusieurs objets de la même classe sont présents simultanément.

### Étage 2 — Détection d'anomalies (Autoencodeur)

L'autoencodeur est un réseau de neurones convolutif entraîné **uniquement sur des images normales**. Son fonctionnement repose sur un principe simple :

```
Image NORMALE   →  reconstruction fidèle     →  erreur MSE faible  →  ✅ NORMAL
Image ANORMALE  →  reconstruction imparfaite →  erreur MSE élevée  →  ⚠️ ANOMALIE
```

**Architecture détaillée :**

| Étape | Opération | Dimensions |
|:---|:---|:---|
| Entrée | Image RGB | 128 × 128 × 3 |
| Encodeur — Bloc 1 | Conv2d + BatchNorm + ReLU + MaxPool | 64 × 64 × 32 |
| Encodeur — Bloc 2 | Conv2d + BatchNorm + ReLU + MaxPool | 32 × 32 × 64 |
| Encodeur — Bloc 3 | Conv2d + BatchNorm + ReLU + MaxPool | 16 × 16 × 128 |
| **Espace latent** | Représentation compressée | 8 × 8 × 256 |
| Décodeur — Bloc 1 | ConvTranspose2d + BatchNorm + ReLU | 16 × 16 × 128 |
| Décodeur — Bloc 2 | ConvTranspose2d + BatchNorm + ReLU | 32 × 32 × 64 |
| Décodeur — Bloc 3 | ConvTranspose2d + BatchNorm + ReLU | 64 × 64 × 32 |
| Sortie | ConvTranspose2d + Sigmoid | 128 × 128 × 3 |

### Calibration automatique du seuil

Le seuil de décision n'est pas fixé arbitrairement. Il est calculé automatiquement à partir de la **distribution des erreurs de reconstruction** sur l'ensemble des images normales d'entraînement :

```
seuil = percentile_95(erreurs_reconstruction_images_normales)
```

Ainsi, 95 % des images normales sont correctement classées, et tout ce qui dépasse ce seuil est signalé comme anomalie. Les seuils calculés sont sauvegardés dans `seuils.json`.

---

## 🛠️ Technologies utilisées

<div align="center">

| Catégorie | Outils |
|:---|:---|
| **Langage** | Python 3.10 |
| **Deep Learning** | PyTorch, Ultralytics YOLO11 |
| **Vision** | OpenCV, Pillow |
| **Annotation** | [MakeSense.ai](https://www.makesense.ai/) |
| **Entraînement** | Google Colab (GPU Tesla T4) |
| **Développement** | Ubuntu 22.04 LTS |
| **Déploiement** | Raspberry Pi 3 + Camera Module V2 |
| **Optimisation** | ONNX, NCNN |

</div>

---

## 📁 Structure du dépôt

```
detection-defauts-vision-artificielle/
│
├── 📂 training/                          # Scripts d'entraînement (Google Colab)
│   ├── train_yolo11.py                   # Entraînement du détecteur YOLO11n
│   ├── train_autoencoder.py              # Entraînement des autoencodeurs
│   └── export_models.py                  # Export ONNX / NCNN
│
├── 📂 detection/                         # Scripts d'inférence
│   ├── detection_live_ubuntu.py          # Application temps réel (PC Ubuntu)
│   ├── detection_live_pi.py              # Application temps réel (Raspberry Pi)
│   └── detection_image.py                # Analyse d'une image unique
│
├── 📂 models/                            # Modèles entraînés
│   ├── README.md                         # Lien de téléchargement des poids
│   └── .gitkeep
│
├── 📂 docs/                              # Documentation
│   ├── rapport_pfe.pdf                   # Rapport complet du projet
│   └── presentation.pdf                  # Slides de soutenance
│
├── 📄 requirements.txt                   # Dépendances PC
├── 📄 requirements_pi.txt                # Dépendances Raspberry Pi
├── 📄 .gitignore
├── 📄 LICENSE
└── 📄 README.md
```

---

## ⚙️ Installation

### Prérequis

- Python 3.10 ou supérieur
- Une caméra (webcam USB ou Raspberry Pi Camera)
- 4 Go de RAM minimum

### 1. Cloner le dépôt

```bash
git clone https://github.com/VOTRE_USERNAME/detection-defauts-vision-artificielle.git
cd detection-defauts-vision-artificielle
```

### 2. Installer les dépendances (PC Ubuntu / Windows)

```bash
# Version CPU (recommandée si pas de GPU NVIDIA)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Autres dépendances
pip install -r requirements.txt
```

### 3. Télécharger les modèles pré-entraînés

Les fichiers de poids ne sont pas versionnés (trop volumineux pour Git). Téléchargez-les et placez-les comme suit :

```
models/
├── best_ncnn_model_4classes/
│   ├── best.ncnn.bin
│   └── best.ncnn.param
├── best_yolo11_4classes.pt
└── models_anomaly/
    ├── football_autoencoder.pth
    ├── pepper_autoencoder.pth
    ├── keyboard_autoencoder.pth
    ├── bottle_autoencoder.pth
    └── seuils.json
```

📥 **[Télécharger les modèles](VOTRE_LIEN_GOOGLE_DRIVE)**

### 4. Vérifier l'installation

```bash
python3 -c "
import cv2, torch, ultralytics, numpy, PIL
print('✅ OpenCV      :', cv2.__version__)
print('✅ PyTorch     :', torch.__version__)
print('✅ Ultralytics :', ultralytics.__version__)
print('✅ NumPy       :', numpy.__version__)
print('✅ Pillow      :', PIL.__version__)
"
```

---

## ▶️ Utilisation

### Détection en temps réel

```bash
cd detection/
python3 detection_live_ubuntu.py
```

**Commandes clavier :**

| Touche | Action |
|:---:|:---|
| <kbd>S</kbd> | Figer l'image et analyser un objet (saisir son numéro) |
| <kbd>Q</kbd> | Quitter l'application |

**Déroulement typique d'une session :**

```
📷 Caméra démarrée !
✅ YOLO11 chargé
✅ Autoencodeur chargé : football
✅ Autoencodeur chargé : pepper
✅ Autoencodeur chargé : keyboard
✅ Autoencodeur chargé : bottle

[Appui sur S]

📦 Objets détectés :
  1 : bottle (96.2%)
  2 : football (88.4%)

Numéro à analyser : 1

========================================
  Objet    : #1 bottle
  Erreur   : 0.005065
  Seuil    : 0.012000
  Résultat : NORMAL
========================================
✅ Objet normal.
```

### Analyse d'une image unique

```bash
python3 detection_image.py --image chemin/vers/image.jpg --objet 1
```

---

## 📊 Dataset

### Composition

Le dataset a été **entièrement constitué manuellement** pour ce projet, avec plus de **700 images** réparties sur 4 classes.

| ID | Classe | Description |
|:---:|:---|:---|
| `0` | 🏐 **football** | Ballons de football |
| `1` | 🌶️ **pepper** | Feuilles de poivron (détection de maladies) |
| `2` | ⌨️ **keyboard** | Claviers d'ordinateur |
| `3` | 🍾 **bottle** | Bouteilles plastiques transparentes |

### Conditions de capture

Afin de garantir la robustesse du modèle, les images ont été prises dans des conditions volontairement variées :

- 💡 **Éclairages différents** (lumière naturelle, artificielle, faible luminosité)
- 🖼️ **Arrière-plans complexes** et changeants
- 📐 **Angles et distances multiples**
- 🔀 **Objets superposés** ou partiellement occultés

### Pipeline de préparation

```
Étape 1              Étape 2               Étape 3              Étape 4
─────────            ─────────             ─────────            ─────────
📷 Filtrage      →   ✂️ Doublons       →   🔍 Corruption    →   📏 Prétraitement
des classes          Suppression des       Élimination des      Redimensionnement
(4 classes)          images dupliquées     fichiers illisibles  en 640×640 (PNG)
```

### Annotation

Les bounding boxes ont été tracées manuellement avec **[MakeSense.ai](https://www.makesense.ai/)**, puis exportées au format YOLO.

**Format des labels YOLO** — un fichier `.txt` par image, une ligne par objet :

```
<classe> <x_centre> <y_centre> <largeur> <hauteur>
```

Exemple concret :

```
1 0.506 0.483 0.892 0.930
```

> ⚠️ Toutes les coordonnées sont **normalisées** entre 0 et 1 par rapport aux dimensions de l'image.

### Organisation des dossiers

```
dataset/                              dataset_anomaly/
├── images/                           ├── football/
│   ├── train/                        │   └── train/normal/     ← images normales uniquement
│   └── val/                          ├── pepper/
├── labels/                           │   └── train/normal/
│   ├── train/                        ├── keyboard/
│   └── val/                          │   └── train/normal/
└── data.yaml                         └── bottle/
                                          └── train/normal/
```

---

## 🎓 Entraînement

### Modèle de détection — YOLO11n

Le modèle exploite le **transfer learning** à partir des poids pré-entraînés sur COCO (80 classes, 330 000 images).

```
Phase 1 — Chargement          Phase 2 — Transfer Learning       Phase 3 — Réentraînement
────────────────────          ───────────────────────────       ────────────────────────
COCO Dataset                  Couches génériques conservées     Dataset personnalisé
80 classes générales      →   (lignes, formes, textures)    →   Ajustement des poids
Connaissances apprises        Couche de sortie remplacée        sur nos 4 classes
                              80 classes → 4 classes            → Modèle final optimisé
```

**Hyperparamètres :**

| Paramètre | Valeur |
|:---|:---:|
| Modèle de base | `yolo11n.pt` |
| Taille des images | 640 × 640 |
| Batch size | 4 |
| Epochs | 20 |
| Optimiseur | AdamW (auto) |
| Patience (early stopping) | 10 |
| Environnement | Google Colab — GPU Tesla T4 |

```bash
python3 training/train_yolo11.py
```

### Modèles d'anomalie — Autoencodeurs

**Un autoencodeur distinct est entraîné pour chaque classe**, car chaque type d'objet possède ses propres caractéristiques visuelles.

| Paramètre | Valeur |
|:---|:---:|
| Taille des images | 128 × 128 |
| Batch size | 16 |
| Epochs | 50 |
| Fonction de perte | MSELoss |
| Optimiseur | Adam (lr = 0.001) |
| Scheduler | ReduceLROnPlateau (factor 0.5, patience 5) |
| Augmentation | Flip, Rotation ±20°, ColorJitter, Perspective |

```bash
python3 training/train_autoencoder.py
```

### Export pour l'embarqué

```bash
python3 training/export_models.py --format ncnn --imgsz 320
```

| Format | Plateforme cible | Gain de vitesse |
|:---|:---|:---:|
| `.pt` | PC (PyTorch natif) | référence |
| `.onnx` | Multi-plateforme | ×2 |
| `NCNN` | ARM / Raspberry Pi | ×4 à ×5 |

---

## 📈 Résultats

### Performances du détecteur YOLO11n

| Classe | Précision | Rappel | mAP@50 | mAP@50-95 |
|:---|:---:|:---:|:---:|:---:|
| 🏐 football | 0.983 | 1.000 | **0.995** | 0.933 |
| 🌶️ pepper | 0.985 | 1.000 | **0.995** | 0.869 |
| ⌨️ keyboard | 0.999 | 0.818 | **0.967** | 0.630 |
| **Moyenne** | **0.989** | **0.939** | **0.986** | **0.811** |

### Seuils d'anomalie calibrés

| Classe | Seuil (MSE) | Images d'entraînement |
|:---|:---:|:---:|
| 🏐 football | 0.017434 | 272 |
| 🌶️ pepper | 0.005336 | 178 |
| ⌨️ keyboard | 0.029445 | — |
| 🍾 bottle | 0.012000 | 210 |

### Performances temps réel

| Plateforme | Format modèle | FPS | Résolution |
|:---|:---|:---:|:---:|
| PC Ubuntu (CPU) | PyTorch `.pt` | 12–15 | 640 × 480 |
| PC Ubuntu (CPU) | NCNN | 20–25 | 640 × 480 |
| Raspberry Pi 3 | ONNX | 3–5 | 320 × 240 |
| Raspberry Pi 3 | NCNN | 6–10 | 320 × 240 |

---

## 🍓 Déploiement sur Raspberry Pi

### Matériel requis

- Raspberry Pi 3 Model B (ou supérieur)
- Raspberry Pi Camera Module V2
- Carte microSD 16 Go minimum
- Alimentation 5V / 2.5A

### Installation

```bash
# Mise à jour du système
sudo apt update && sudo apt upgrade -y

# Dépendances système
sudo apt install -y python3-pip python3-opencv libatlas-base-dev

# PyTorch CPU (ARM)
pip3 install torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu \
    --break-system-packages

# Autres dépendances
pip3 install -r requirements_pi.txt --break-system-packages
```

### Activation de la caméra

```bash
sudo raspi-config
# → Interface Options → Camera → Enable

sudo reboot

# Test
libcamera-hello
```

### Transfert des fichiers depuis le PC

```bash
scp -r models/ utilisateur@IP_DU_PI:/home/utilisateur/projet_detection/
scp detection/detection_live_pi.py utilisateur@IP_DU_PI:/home/utilisateur/projet_detection/
```

### Lancement

```bash
cd ~/projet_detection
python3 detection_live_pi.py
```

---

## ⚠️ Limites et perspectives

### Limites identifiées

| Limite | Description |
|:---|:---|
| **Objets transparents** | La détection d'anomalies sur les bouteilles transparentes est perturbée par l'arrière-plan visible à travers l'objet. Un fond uniforme améliore nettement les résultats. |
| **Performances embarquées** | Le Raspberry Pi 3 plafonne à ~10 FPS. Un Pi 4/5 ou un accélérateur Coral USB serait préférable pour un usage industriel. |
| **Taille du dataset** | Certaines classes disposent de peu d'exemples défectueux, ce qui limite la validation quantitative du détecteur d'anomalies. |
| **Sensibilité au seuil** | Le percentile 95 est un compromis ; un ajustement manuel reste parfois nécessaire selon l'application. |

### Pistes d'amélioration

- [ ] Remplacer la MSE par la métrique **SSIM** (Structural Similarity) pour les objets transparents
- [ ] Explorer des architectures plus avancées : **PatchCore**, **PaDiM**, **VAE**
- [ ] Générer une **carte de chaleur** localisant précisément la zone défectueuse
- [ ] Migrer vers un **Raspberry Pi 5** ou intégrer un **Google Coral USB Accelerator**
- [ ] Développer une **interface web** (Flask / FastAPI) pour la supervision à distance
- [ ] Ajouter un **système d'alerte** (email, notification) en cas d'anomalie détectée
- [ ] Constituer un dataset de défauts plus large pour une **validation quantitative** rigoureuse

---

## 👥 Auteurs

<div align="center">

| | |
|:---:|:---:|
| **Mouheb Nouaili** | **Selim Ghouaiel** |

**Encadrantes :** Mme Achwek Ben Saied · Mme Mariem Ben Abdallah

**Évaluatrice :** Mme Nourchene Bradai

<br/>

École Nationale d'Électronique et des Télécommunications de Sfax (ENET'Com)

Université de Sfax — Tunisie

*Projet de Fin d'Année soutenu le 22 Avril 2026*

</div>

---

## 📚 Références

- [Ultralytics YOLO11 Documentation](https://docs.ultralytics.com/models/yolo11/)
- [PyTorch Documentation](https://pytorch.org/docs/stable/index.html)
- [NCNN — Tencent](https://github.com/Tencent/ncnn)
- [MakeSense.ai — Outil d'annotation](https://www.makesense.ai/)
- [OpenCV Documentation](https://docs.opencv.org/)
- Redmon, J. et al. — *You Only Look Once: Unified, Real-Time Object Detection*, CVPR 2016
- Hinton, G. & Salakhutdinov, R. — *Reducing the Dimensionality of Data with Neural Networks*, Science 2006

---

## 📄 Licence

Ce projet est distribué sous licence **MIT**. Voir le fichier [LICENSE](LICENSE) pour plus de détails.

---

<div align="center">

**⭐ Si ce projet vous a été utile, n'hésitez pas à lui laisser une étoile !**

</div>
