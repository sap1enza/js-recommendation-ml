# E-commerce Recommendation System — TensorFlow.js

A browser-based machine learning study project that trains and runs a neural product recommendation model entirely client-side using TensorFlow.js. No backend, no server-side inference — the model is built, trained, and queried directly in the browser.

## Purpose

This project was built as a study tool for understanding how neural recommendation systems work. The idea is to make the model's behaviour visible and interactive: you adjust a customer profile (age, location, purchase frequency, etc.) and observe how the predicted product recommendations change in real time. Training configuration (epochs, learning rate, optimizer, etc.) is also exposed so you can experiment with how those choices affect results.

<img width="1804" height="1048" alt="Captura de Tela 2026-02-26 às 19 45 55" src="https://github.com/user-attachments/assets/8a7fdee2-8501-4558-9dc6-47569d7c9bd2" />



## How it works

### Dataset

The model trains on a real e-commerce shopping behaviour dataset (~3,900 customers) sourced from Kaggle. Each row represents one customer with demographic attributes, purchase history, and behavioural signals.

**Dataset:** [Customer Shopping Behaviour Analysis — Kaggle](https://www.kaggle.com/datasets/wardabilal/customer-shopping-behaviour-analysis)

Features used:

| Feature | Type |
|---|---|
| Age | Numeric (normalised 0–1) |
| Gender | Categorical embedding |
| Location | Categorical embedding (US states) |
| Season | Categorical embedding |
| Frequency of Purchases | Categorical embedding |
| Discount Applied | Binary |
| Previous Purchases | Numeric |
| Payment Method | Categorical (training only) |
| Item Purchased | Categorical embedding (shared) |
| Category, Color, Season | Categorical embeddings (product side) |

### Model architecture

The model is a **neural collaborative filtering** network built with the TensorFlow.js functional API. It scores every (user, product) pair and learns which products a given customer profile is likely to buy.

Key design choices:

- **Embedding layers** for all categorical features — the network learns dense vector representations rather than using one-hot encoding. Item embeddings are *shared* between the product side and the user taste side, so both live in the same learned item space.
- **User taste vector** — the user's previously purchased item is embedded and used as a taste signal fed into the network alongside demographic features.
- **Binary cross-entropy loss** — the task is framed as: given this user and this product, did the user buy it? (1 = yes, 0 = no). All (user, product) pairs in the dataset are used for training.
- **Dropout (0.2)** between the two dense layers to reduce overfitting.
- **Configurable training** — epochs, batch size, learning rate, validation split, optimizer, and shuffle are all adjustable from the UI.

```
Inputs (per user–product pair)
  Product: item · category · color · season      → embedding layers
  User:    age · discount                         → numeric
           gender · location · frequency          → embedding layers
           taste (item history)                   → shared item embedding → global avg pool
                    ↓
             Concatenate all features
                    ↓
              Dense(64, relu)
                    ↓
              Dropout(0.2)
                    ↓
              Dense(32, relu)
                    ↓
              Dense(1, sigmoid)  → score ∈ [0, 1]
```

### Web Worker

Training runs inside a **Web Worker** so the UI never blocks. The main thread sends the dataset and config to the worker via `postMessage`; the worker streams epoch logs back to the main thread as training progresses.

### Persistence

After training, the model is automatically persisted:
- **Model weights + topology** → IndexedDB via `tf.save('indexeddb://recommendation-model')` (accessible from the worker)
- **Vocabulary/context** (index maps, product catalog, normalisation stats) → `localStorage`

On the next page load both are restored so you can run recommendations without retraining.

### Visualisation

[TensorFlow.js Vis](https://js.tensorflow.org/api_vis/latest/) renders live loss and accuracy charts in the tfvis side panel during training.

## Running the project

```bash
npm install
npm run start     # compiles Tailwind CSS + starts browser-sync on http://localhost:3000
```

To build CSS once without watching:

```bash
npm run build:css
```

## References

### Dataset
- [Customer Shopping Behaviour Analysis — Kaggle](https://www.kaggle.com/datasets/wardabilal/customer-shopping-behaviour-analysis)

### TensorFlow.js
- [Deep Learning Model with TensorFlow.js — IBM Developer](https://developer.ibm.com/tutorials/coding-a-deep-learning-model-using-tensorflow-javascript/)
- [Finding Intent to Buy with TensorFlow.js — George Perry](https://medium.com/@GeorgePerry/finding-intent-to-buy-from-instagram-comments-with-tensorflow-js-3f764c132be7)
- [Reinforcement Learning in the Browser — Pierre Rouhard](https://medium.com/@pierrerouhard/reinforcement-learning-in-the-browser-an-introduction-to-tensorflow-js-9a02b143c099)
- [tfjs-mountaincar — GitHub](https://github.com/prouhard/tfjs-mountaincar)
- [Reinforcement Learning in JavaScript — Scribbler](https://scribbler.live/2024/06/28/Reinforcement-Learning-in-JavaScript.html)
- [Dino Run with TF.js — Paperspace](https://blog.paperspace.com/dino-run/)

### ML Visualisation
- [Neural Networks Explained — AWS MLU](https://mlu-explain.github.io/neural-networks/)
- [AWS MLU Explain — GitHub](https://github.com/aws-samples/aws-mlu-explain)
- [Awesome ML Visualizations — Analytics Vidhya](https://medium.com/analytics-vidhya/awesome-machine-learning-visualizations-5208f1617ec5)
- [Vector Storage for the Browser — Nitai Aharoni](https://nitaiaharoni1.medium.com/introducing-vector-storage-a-lightweight-vector-database-for-the-browser-bc10775fd9dd)
