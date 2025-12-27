# Optimized NNR Classifier

A robust implementation of the Nearest Neighbor Radius (NNR) algorithm for classification tasks, written in Python.

This project implements a custom classifier from scratch, featuring advanced preprocessing and hyperparameter tuning to maximize accuracy on high-dimensional datasets.

## 🚀 Key Features

* **Algorithm:** Radius Neighbors Classifier with a custom implementation.
* **Distance Metric:** Uses **Manhattan Distance (L1 Norm)** instead of Euclidean distance to better handle high-dimensional feature spaces.
* **Robust Preprocessing:** Implements **Z-Score Standardization** (Scaling) to handle outliers and varying feature scales effectively.
* **Smart Fallback:** Includes a fallback mechanism to **1-NN (Nearest Neighbor)** for outliers that fall outside the specified radius, preventing "blind" guessing.
* **Hyperparameter Tuning:** Automated Grid Search to find the optimal radius for the dataset.

## 🛠️ Usage

1.  Ensure you have `pandas`, `numpy`, and `sklearn` installed.
2.  Configure your dataset paths in `config.json`.
3.  Run the classifier:

```bash
python main.py