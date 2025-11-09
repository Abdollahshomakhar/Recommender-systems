# MovieLens Recommender System with PyTorch

This project is a **Neural Network-based Movie Recommender System** using the [MovieLens ml-latest-small](https://grouplens.org/datasets/movielens/latest/) dataset. The system uses user and item features to predict ratings and recommend movies for new or existing users.

---

## Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Usage](#usage)
- [Model Architecture](#model-architecture)
- [Prediction Example](#prediction-example)
- [License](#license)

---

## Overview
This project implements a **collaborative filtering** recommender system enhanced with **user and item neural networks** in PyTorch. The network learns embeddings for users and items and predicts ratings using the dot product of embeddings. Predictions are normalized using **L2 normalization** and ratings are scaled to \([-1,1]\) range.

---

## Features
- Neural network-based user and item embeddings.
- Works with **content-based features** (genres, average ratings, rating counts).
- Supports predicting ratings for **existing users** and generating recommendations for **new users**.
- Training and evaluation using **MSE loss**.
- Fully compatible with **GPU acceleration**.

---

## Installation

Clone the repository and install required packages:

```bash
git clone <your-repo-url>
cd <repo-folder>
pip install -r requirements.txt
```

Required packages:

Python 3.8+

numpy, pandas

scikit-learn

torch

tqdm

tabulate


Model Architecture
Base Neural Network (BaseNN)

Input Layer → 256 → 128 → 32 (output embeddings)

ReLU activations

L2 Normalization on output embeddings

Recommender Model (RecommenderModel)

Two separate BaseNNs for users and items

Dot product between user and item embeddings for rating prediction

## Acknowledgements / Credits
- Some parts of this code, especially the architecture and preprocessing steps, are inspired by **Andrew Ng's lectures and courses on Recommender Systems**.
- MovieLens dataset provided by [GroupLens](https://grouplens.org/datasets/movielens/).
