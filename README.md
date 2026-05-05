# NLP Projects

A collection of deep learning projects covering natural language processing and image classification using neural networks.

---

## Projects

### 1. Sentiment Analysis on IMDB Movie Reviews

Binary sentiment classification (positive / negative) on the IMDB dataset using an LSTM-based neural network.

**Dataset**

| Property | Details |
| --- | --- |
| Source | IMDB Movie Reviews |
| Total Samples | 50,000 reviews |
| Train / Test Split | 25,000 / 25,000 |
| Classes | Positive (1), Negative (0) |
| Vocabulary Size | Top 10,000 most frequent words |
| Max Sequence Length | 300 words |

**Techniques**

- Word indexing, sequence padding, one-hot encoding
- Stopword and punctuation removal
- Word-to-index mapping and decoding

**Model Architecture**

- Embedding layer (vocab=10K, dim=100)
- LSTM (100 units, `return_sequences=True`, recurrent dropout=0.01)
- TimeDistributed Dense (100 units, tanh)
- Flatten → Dense layers (64 → 32 → 16) with BatchNorm and Dropout (0.3)
- Output: Dense (1 unit, sigmoid)

**Results**

| Metric | Score |
| --- | --- |
| Test Accuracy | 84.72% |
| Best Val Accuracy | 85.26% |
| Optimizer | Adam (lr=1e-5) |
| Loss | Binary Crossentropy |

---

### 2. Sarcasm Detection on News Headlines

Binary sarcasm classification (sarcastic / non-sarcastic) on news headlines using GloVe embeddings and a Bidirectional LSTM network.

**Dataset**

| Property | Details |
| --- | --- |
| Source | Sarcasm Headlines Dataset (Huffington Post + The Onion) |
| Total Samples | 26,709 headlines |
| Train / Test Split | 20,031 / 6,678 |
| Classes | Sarcastic (1), Non-Sarcastic (0) |
| Vocabulary Size | Top 10,000 words + OOV token |
| Max Sequence Length | 15 words |

**Techniques**

- Text cleaning: URL/emoji/mention removal, contraction expansion
- Keras Tokenizer with OOV token handling
- GloVe pre-trained word embeddings (6B, 200-dimensional)
- Embedding matrix construction (28,546 × 200)

**Model Architecture**

- Embedding layer (GloVe 200-dim, non-trainable, ~5.7M params)
- Bidirectional LSTM (200 units, recurrent dropout=0.5)
- Bidirectional LSTM (100 units, recurrent dropout=0.5)
- TimeDistributed Dense (100 units, tanh)
- Flatten → Dense layers (1024 → 256 → 64) with BatchNorm and Dropout (0.3)
- Output: Dense (1 unit, sigmoid)

**Results**

| Metric | Details |
| --- | --- |
| Total Parameters | ~8.59M (5.7M non-trainable GloVe) |
| Optimizer | Adam (lr=1e-5) |
| Loss | Binary Crossentropy |
| Example Prediction | "woman unaware she is only person on acid at james taylor concert" → Sarcastic (0.94 confidence) |

---

### 3. ANN for Digit Recognition (SVHN)

Multi-class digit classification on the Street View House Numbers (SVHN) dataset using a deep feedforward neural network with batch normalization.

**Dataset**

| Property | Details |
| --- | --- |
| Source | SVHN — Street View House Numbers (Single Grey Format) |
| Train Samples | 42,000 |
| Validation Samples | 60,000 |
| Test Samples | 18,000 |
| Image Size | 32×32 pixels (grayscale, flattened to 1,024 features) |
| Classes | 10 (digits 0–9) |

**Techniques**

- Min-Max Scaling and StandardScaler for feature normalization
- PCA for dimensionality reduction (26 components for 90% variance)
- 2D PCA visualization for data exploration
- Class distribution analysis across train/validation/test splits

**Model Architecture**

- Input: 1,024 units (flattened image)
- 6 hidden layers: 1024 → 512 → 256 → 128 → 64 → 32 → 16 units (ReLU + BatchNorm each)
- Output: 10 units (softmax)
- Optimizer: Adam (lr=0.001) | Loss: Sparse Categorical Crossentropy
- Callback: Early Stopping (patience=6, min_delta=0.001)

**Results**

| Metric | Score |
| --- | --- |
| Test Accuracy | 99.33% |
| Test Loss | 0.0233 |
| Macro Avg Precision / Recall / F1 | ~0.99 across all 10 classes |

---

## Project Structure

```text
NLP_Projects/
├── NLP_1_Sentiment_Analysis.ipynb   # IMDB Sentiment Analysis
├── NLP_2_Sarcasm_Detection.ipynb    # Sarcasm Detection on Headlines
└── ANN.ipynb                        # ANN Digit Recognition on SVHN
```

---

## Tech Stack

- **Language**: Python
- **DL Framework**: TensorFlow / Keras
- **NLP**: NLTK, GloVe Embeddings (6B.200d)
- **ML**: Scikit-learn (PCA, StandardScaler)
- **Data**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn

---

## How to Run

1. Clone the repository:

   ```bash
   git clone https://github.com/Drishti-Chopra/NLP_Projects.git
   cd NLP_Projects
   ```

2. Install dependencies:

   ```bash
   pip install tensorflow keras nltk scikit-learn pandas numpy matplotlib seaborn
   ```

3. For Sarcasm Detection, download GloVe embeddings:

   ```bash
   # Download glove.6B.zip from https://nlp.stanford.edu/projects/glove/
   # Extract and place glove.6B.200d.txt in your working directory
   ```

4. For ANN, ensure `SVHN_single_grey1.h5` is in your working directory.

5. Open and run the notebooks in Jupyter.

---

## Author

**Drishti Chopra**  
[GitHub](https://github.com/Drishti-Chopra)
