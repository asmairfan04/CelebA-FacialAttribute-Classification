# CelebA Facial Attribute Classification — VGG16 Transfer Learning

Multi-label facial attribute classification on the **CelebA dataset** (200K+ celebrity face images) using **VGG16** as a frozen feature extractor. Four research tasks explore different combinations of facial attributes and facial landmark geometry.

## Dataset

[CelebA (Large-scale CelebFaces Attributes)](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset) — 202,599 face images with:
- **40 binary attribute annotations** (Male, Smiling, Bushy_Eyebrows, Arched_Eyebrows, etc.)
- **5 facial landmark coordinates** per image (eyes, nose, mouth corners)
- Pre-defined train / validation / test splits

## Research Tasks

### R1 — Gender + Bushy Eyebrows
Multi-label binary classification: predict **Male** and **Bushy_Eyebrows** simultaneously.

- **Model**: VGG16 (frozen) → Flatten → Dense(512, ReLU) → Dense(256, ReLU) → Dense(2, Sigmoid)
- **Optimizer**: SGD (lr=0.0001) · **Loss**: Binary Cross-Entropy
- **Input**: 64×64 RGB face images, batch size 32

---

### R2 — Gender + Arched Eyebrows
Multi-label binary classification: predict **Male** and **Arched_Eyebrows** simultaneously.

- **Model**: VGG16 (frozen) → Flatten → Dense(512, ReLU) → Dense(216, ReLU) → Dense(2, Sigmoid)
- **Optimizer**: Adam (lr=0.0001) · **Loss**: Binary Cross-Entropy

---

### R3 — Gender + Eye Width Index (Quartile)
Combines image-based classification with facial geometry. The **eye width index** (`righteye_x − lefteye_x`) is normalised and binned into quartiles (Q1–Q4), then jointly predicted with gender.

- **Feature engineering**: landmark-derived eye span → normalised → 4-class quartile encoding
- **Targets**: Q1, Q2, Q3, Q4, Male (5 outputs)
- **Model**: VGG16 (frozen) → Flatten → Dense(512) → Dense(256) → Dense(128) → Dense(64) → Dense(5, Sigmoid)
- **Finding**: Males predominantly fall in Q2–Q3 of the eye width distribution

---

### R4 — Smiling + Mouth Width Index (Quartile)
Same geometric approach applied to mouth width. The **mouth width index** (`rightmouth_x − leftmouth_x`) is normalised and quartile-encoded, then jointly predicted with the Smiling attribute.

- **Feature engineering**: landmark-derived mouth span → normalised → 4-class quartile encoding
- **Targets**: Q1, Q2, Q3, Q4, Smiling (5 outputs)
- **Model**: VGG16 (frozen) → Flatten → Dense(512) → Dense(256) → Dense(128) → Dense(64) → Dense(5, Sigmoid)

---

## Architecture

All tasks share the same backbone:

```
VGG16 (ImageNet weights, frozen)
        ↓
   Flatten
        ↓
  Dense layers (task-specific depth)
        ↓
  Sigmoid output (multi-label)
```

Transfer learning is applied by freezing all VGG16 weights and training only the custom dense head — efficient on large-scale facial data.

## Tech Stack

![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-D00000?style=flat&logo=keras&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-27338e?style=flat&logo=OpenCV&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white)

## Setup

```bash
pip install tensorflow keras pandas numpy opencv-python matplotlib seaborn scikit-learn kaggle
```

**Download the dataset** (requires a Kaggle account):
```bash
kaggle datasets download -d jessicali9530/celeba-dataset
unzip celeba-dataset.zip -d celeba-dataset
```

Then open `CelebA_FacialAttribute_Classification.ipynb` in Jupyter or Google Colab and run cells sequentially.

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| VGG16 frozen weights | Leverages rich ImageNet facial features without overfitting on a large but noisy dataset |
| Custom `tf.keras.utils.Sequence` generators | Memory-efficient batching for 200K+ images |
| Landmark-derived quartile features | Encodes facial geometry as structured targets alongside visual attributes |
| Binary cross-entropy for multi-label | Each attribute treated as an independent binary prediction |
| 64×64 input resolution | Balances spatial detail with training speed across 160K+ training images |
