# 🖼️ Image Captioning Using CNN + LSTM

> Automatically generating natural language descriptions for images using deep learning — combining Convolutional Neural Networks for visual feature extraction with LSTM-based sequence generation.


---

## 📌 Overview

This project builds an end-to-end image captioning system trained on the **Flickr8K dataset** (8,000 images, 5 captions each). We implemented and compared multiple deep learning architectures to generate contextually accurate, fluent captions for unseen images.

The system integrates:
- **CNN / Pre-trained models** → extract rich visual feature vectors from images
- **LSTM decoder** → generates natural language captions word-by-word from those features

---

## 🏗️ Models Implemented

| Model | Feature Vector Size | BLEU Score |
|---|---|---|
| Custom CNN + LSTM (Proposed) | 1024 | 0.516 |
| ResNet50 + LSTM | 2048 | 0.431 |
| DenseNet201 + LSTM | 1920 | 0.509 |
| **Fine-tuned DenseNet201 + LSTM** | **1920** | **0.533** ✅ |
| InceptionV3 + LSTM | 2048 | 0.483 |

> ✅ **Fine-tuned DenseNet201 achieved the highest BLEU score (0.533)** and was selected as the best-performing model.

---

## 🗂️ Project Structure

```
image-captioning/
│
├── Image_Captioning_Final_Models_ResNet.ipynb   # Main notebook — all models & experiments
│
├── results/
│   ├── bleu_scores_comparison.png               # BLEU score comparison chart
│   ├── sample_caption_dogs_snow.png             # Sample predicted caption (dogs in snow)
│   ├── sample_caption_tennis.png                # Sample predicted caption (tennis court)
│   └── feature_importance_plots.png             # Token frequency & caption length plots
│
├── images/
│   └── architecture_lstm.png                    # CNN+LSTM model architecture diagram
│
├── Deep_Learning_-_Image_Captioning_CNN_.pdf    # Full project report
├── ImageCaptioning_Presentation.pptx            # Project presentation slides
├── requirements.txt                             # Python dependencies
├── .gitignore                                   # Files excluded from version control
└── README.md
```

---

## 📦 Dataset

**Flickr8K** — 8,000 images each with 5 human-written captions.

> ⚠️ The dataset is **not included** in this repo due to size and licensing. Download it from Kaggle:

### Option 1 — Kaggle API (recommended)
```bash
# Install Kaggle CLI
pip install kaggle

# Place your kaggle.json API key in ~/.kaggle/
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

# Download dataset
kaggle datasets download -d adityajn105/flickr8k
unzip flickr8k.zip -d data/
```

### Option 2 — Manual
Visit: https://www.kaggle.com/datasets/adityajn105/flickr8k  
Download and extract into a `data/` folder at the project root.

**Expected structure after download:**
```
data/
├── Images/          # 8,000 .jpg image files
└── captions.txt     # Image-caption mappings
```

---

## ⚙️ Setup & Installation

### 1. Clone the repo
```bash
git clone https://github.com/Dhwanijoshi3/image-captioning.git
cd image-captioning
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download NLTK data
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

### 5. Run the notebook
```bash
jupyter notebook Image_Captioning_Final_Models_ResNet.ipynb
```

---

## 🔄 Pipeline

```
Raw Images + Captions
        │
        ▼
┌─────────────────────────────┐
│      DATA PREPROCESSING     │
│  • Caption tokenization     │
│  • Lowercase + punctuation  │
│    removal (NLTK)           │
│  • Vocab building (8,372)   │
│  • Sequence padding (len 36)│
│  • Image resize → 224×224  │
│  • Pixel normalization [0,1]│
│  • Train/test split         │
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│    FEATURE EXTRACTION       │
│  Pre-trained CNN encoder:   │
│  ResNet50 / DenseNet201 /   │
│  InceptionV3 / Custom CNN   │
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│    CAPTION GENERATION       │
│  LSTM decoder:              │
│  • Embedding layer (256d)   │
│  • LSTM (256 units)         │
│  • Concatenate + Dense      │
│  • Softmax over vocab       │
│  • Adam optimizer           │
│  • Categorical cross-entropy│
└─────────────────────────────┘
        │
        ▼
┌─────────────────────────────┐
│      EVALUATION             │
│  BLEU-1/2/3/4 scores        │
│  Confusion matrix           │
│  Architecture comparison    │
└─────────────────────────────┘
```

---

## 📊 Sample Results

**Input Image:** Two dogs playing in snow  
**Predicted Caption (DenseNet):** *"a brown dog is running in the snow"*  
**Actual Captions:**
- *"Two dogs in snow"*
- *"Two blond dogs sniff one another"*
- *"Two tan dogs play in the snow"*

---

**Input Image:** Tennis court scene  
**Predicted Caption (DenseNet):** *"Two women are playing tennis on a court"*  
**Actual Captions:**
- *"A group of people standing on a tennis court"*
- *"Two women playing tennis on a green court"*

---

## 🧠 Key Findings

- **DenseNet201** outperformed all other architectures — its dense connectivity (each layer connected to all prior layers) enables superior feature reuse and extraction
- **Fine-tuning** DenseNet201 (removing top layer, ImageNet weights, avg pooling, 200×200 input) improved BLEU from 0.509 → 0.533
- **Age, word frequency analysis** confirmed dataset bias toward human/animal subjects — important for understanding model generalization limits
- ResNet50 scored lowest (0.431) — skip connections between adjacent layers limit long-range feature learning compared to DenseNet's dense blocks

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Deep Learning | TensorFlow, Keras |
| Pre-trained Models | ResNet50, DenseNet201, InceptionV3 (ImageNet weights) |
| NLP / Text Processing | NLTK, Keras Tokenizer |
| Data Handling | NumPy, pandas |
| Visualization | Matplotlib, Seaborn |
| Evaluation | BLEU Score (nltk.translate) |
| Environment | Jupyter Notebook, Python 3.8+ |

---

## 🔮 Future Work

- Integrate **attention mechanisms** to let the model focus on relevant image regions per word
- Experiment with **transformer-based** architectures (e.g., ViT + GPT-2)
- Scale to **Flickr30K or MS-COCO** datasets for improved generalization
- Build a **web demo** for real-time caption generation from uploaded images
- Explore **beam search** decoding instead of greedy for more diverse captions

---

**Supervisor:** Dr. Farid Afzali — McMaster University, W Booth School of Engineering & Practice

---

## 📄 License

This project was developed for academic purposes at McMaster University. Dataset usage is subject to [Flickr8K Terms](https://www.kaggle.com/datasets/adityajn105/flickr8k).
