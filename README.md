# Fake News Detection using Deep Learning

## Description
This project implements a fake news detection system using TF-IDF vectorization and a Deep Neural Network (DNN).

## Fake News Detection — DNN Project

This project implements a deep neural network (DNN) to detect fake news from text. Two public datasets were merged and used to train a Keras/TensorFlow model; preprocessing, training, and evaluation were performed in the included notebook.

## Project Overview
- **Goal:** Classify news text as real or fake using a DNN-based text classifier.
- **Approach:** Merge two public datasets, clean and vectorize text, train a feed-forward DNN, and evaluate using standard classification metrics.

## Datasets
I used two public datasets (merged together) to build a larger, more diverse labeled dataset for training and evaluation. Replace the placeholder names/links below with the exact dataset sources used in your work:

- Dataset A — (public dataset name or URL)
- Dataset B — (public dataset name or URL)

After downloading, I merged the datasets, removed duplicates, balanced labels where applicable, and then shuffled the resulting data.

## Preprocessing
The main preprocessing steps performed before training:

1. Text cleaning: lowercasing, removing punctuation, URLs, and extra whitespace.
2. Tokenization: either Keras `Tokenizer` (for embedding/sequence approach) or TF-IDF vectorization.
3. Sequence handling: for tokenized sequences, apply padding to a fixed `max_len`.
4. Train/validation/test split (typical split: 80/10/10 or as configured in the notebook).

The notebook `notebook/fake_newz_DNN.ipynb` contains the exact preprocessing code used.

## Model Architecture
The model is implemented with Keras (TensorFlow backend). A representative architecture used in experiments:

```
Input -> Dense(512, relu) -> Dropout(0.5) -> Dense(256, relu) -> Dropout(0.5) -> Dense(1, sigmoid)
```

This architecture was tuned in the notebook; you can swap in embeddings, convolutional layers, or recurrent layers if desired.

## Training
- **Loss:** Binary crossentropy
- **Optimizer:** Adam (tunable learning rate)
- **Batch size:** 32 (tunable)
- **Epochs:** 5–30 depending on early stopping

Training was performed in the included notebook. The trained model file is saved to `model/fake_news_model.h5`.

## Evaluation
Evaluation metrics reported:

- Accuracy
- Precision, Recall
- F1-score
- Confusion matrix

Final numeric results from experiments are stored in `results.txt`.

## How to Use the Trained Model
Example Python snippet to load and run predictions with the saved model:

```python
from tensorflow.keras.models import load_model
import numpy as np

# load model
model = load_model('model/fake_news_model.h5')

# preprocess your text using the same tokenization/vectorization used during training
# X_new = preprocess_texts(['Example news text...'])

# get predictions (sigmoid output -> probability of class 1)
# preds = model.predict(X_new)
# labels = (preds > 0.5).astype(int)
```

For full preprocessing and prediction pipeline, see `notebook/fake_newz_DNN.ipynb`.

## Files in this repo

- `notebook/fake_newz_DNN.ipynb` — training, preprocessing, and evaluation notebook.
- `model/fake_news_model.h5` — saved Keras model (trained weights).
- `results.txt` — reported metrics and experiment notes.
- `requirements.txt` — project Python dependencies.

## Reproduce
1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Open and run the notebook `notebook/fake_newz_DNN.ipynb` to preprocess data, train models, and reproduce results.

## Notes and Next Steps
- Replace dataset placeholders above with the exact dataset names/URLs you used.
- Consider adding a small `run.py` or inference script for easier CLI usage.

## Contact / Author
If you want help reproducing results or want improvements (data augmentation, alternate architectures, hyperparameter search), get in touch.

---
Last updated: December 26, 2025

