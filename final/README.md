# Bayesian Machine Learning Final Project: Epistemic Uncertainty Quantification

## Overview

This project explores different methods for epistemic uncertainty quantification in deep learning models. We implement and compare various approaches including MC-Dropout, Deep Ensembles, and a novel Jacobian-based estimation method across regression, classification, and adversarial robustness tasks.

The code is organized into separate modules, each implementing a complete experimental pipeline with Jupyter notebooks for analysis and Python scripts for utility functions.

## Project Structure

### 1. Regression (`regression/`)

**Main notebook:** [`regression.ipynb`](regression/regression.ipynb)

Implements epistemic uncertainty quantification methods on a toy regression task (sinusoidal regression with aleatoric uncertainty). The notebook is organized into sections that cover:
- Data generation and visualization
- Model training with different uncertainty quantification approaches
- Evaluation and comparison of epistemic uncertainty estimates

### 2. Classification (`classification/`)

**Main notebooks:**
- [`classification_study.ipynb`](classification/classification_study.ipynb): Experiments with different epistemic uncertainty quantification methods on the MNIST dataset using:
  - MC-Dropout
  - Deep Ensembles
  - Jacobian-based estimation
  
- [`classification_comparison.ipynb`](classification/classification_comparison.ipynb): Performance comparison against simpler baseline models (linear regression, logistic regression, etc.) to assess the utility of the deep learning approaches.

**Supporting files:**
- `models.py`: Model architectures
- `train.py`: Training utilities
- `utils.py`: Helper functions

### 3. Adversarial Attacks (`attacks/`)

**Main notebook:** [`attacks.ipynb`](attacks/attacks.ipynb)

Evaluates the robustness of epistemic uncertainty quantification methods under adversarial attacks, exploring how different approaches respond to perturbed inputs.

**Supporting files:**
- `attacks.py`: Adversarial attack implementations
- `methods.py`: Uncertainty quantification methods
- `models.py`: Model definitions
- `train.py`: Training pipeline

## Getting Started

### Prerequisites

- Python 3.8+
- PyTorch
- NumPy
- Matplotlib
- Jupyter Notebook

### Running the Experiments

1. Navigate to the desired experiment directory:
   ```bash
   cd regression/  # or classification/ or attacks/
   ```

2. Open the Jupyter notebook:
   ```bash
   jupyter notebook
   ```

3. Run the cells sequentially to reproduce the experiments.

## Methods Implemented

- **MC-Dropout**: Monte Carlo Dropout for uncertainty estimation
- **Deep Ensembles**: Training multiple models with different initializations
- **Jacobian-based Estimation**: Novel approach using Jacobian matrices for epistemic uncertainty quantification

## Citation

If you use this code in your research, please cite our work.
