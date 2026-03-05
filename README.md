# Bayesian Machine Learning Project: Epistemic Uncertainty Quantification

## Overview

This repository contains a comprehensive study on epistemic uncertainty quantification in deep learning models. We explore and compare various methods including MC-Dropout, Deep Ensembles, and a novel Jacobian-based approach across both regression and classification tasks, with special attention to adversarial robustness.

The project investigates:
- How different uncertainty quantification methods capture epistemic uncertainty
- The trade-offs between computational efficiency and uncertainty quality
- The behavior of uncertainty estimates under adversarial attacks
- Comparison with traditional baseline models

## Repository Structure

```
code/
├── final/                    # Final, polished experiments (main results)
│   ├── regression/           # Regression experiments
│   ├── classification/       # Classification experiments
│   └── attacks/              # Adversarial attacks experiments
├── toyClassification/        # Exploratory classification work
└── toyRegression/           # Exploratory regression work
```

### Main Results: `final/`

The [`final/`](final/) directory contains the polished experimental results organized into three main chapters. Each chapter includes Jupyter notebooks with detailed analysis and Python scripts with utility functions. See [`final/README.md`](final/README.md) for detailed documentation.

**Key experiments:**
- **Regression** ([`final/regression/`](final/regression/)): Sinusoidal regression with aleatoric uncertainty, comparing different epistemic uncertainty quantification approaches
- **Classification** ([`final/classification/`](final/classification/)): MNIST classification using MC-Dropout, Deep Ensembles, and Jacobian-based methods, with baseline comparisons
- **Adversarial Attacks** ([`final/attacks/`](final/attacks/)): Robustness evaluation of uncertainty quantification methods under adversarial perturbations

### Exploratory Work

#### `toyClassification/`

Initial classification experiments exploring epistemic uncertainty on MNIST. Contains notebooks for:
- Basic classification experiments ([`toyClassification.ipynb`](toyClassification/toyClassification.ipynb))
- Jacobian-based approach development ([`toyClassificationAndJacobian.ipynb`](toyClassification/toyClassificationAndJacobian.ipynb))
- Attack analysis ([`attacks.ipynb`](toyClassification/attacks.ipynb))
- Statistical analysis ([`stats.ipynb`](toyClassification/stats.ipynb))

Key visualizations compare Laplace approximation with ensemble methods through scatter plots, hexbin plots, and rank-based metrics.

#### `toyRegression/`

Initial regression experiments on toy sinusoidal data. Contains:
- Main experiment notebook ([`toyRegression.ipynb`](toyRegression/toyRegression.ipynb))
- Pre-generated datasets (`X.npy`, `Y.npy`, `X_test.npy`, `Y_test.npy`)
- KL divergence results for MC-Dropout and Ensemble methods (CSV files)
- Training checkpoints and logs in [`training_logs/`](toyRegression/training_logs/)

## Methods Implemented

### 1. **MC-Dropout (Monte Carlo Dropout)**
Uncertainty estimation by performing multiple forward passes with dropout enabled at inference time. Computationally efficient but may underestimate uncertainty.

### 2. **Deep Ensembles**
Training multiple neural networks with different random initializations. Provides high-quality uncertainty estimates but requires more computational resources.

### 3. **Jacobian-based Estimation**
Novel approach leveraging the Jacobian matrix of the network to estimate epistemic uncertainty. Offers a theoretical foundation for understanding uncertainty in the parameter space.

## Getting Started

### Prerequisites

```bash
# Python 3.8 or higher
pip install torch torchvision numpy matplotlib jupyter scikit-learn
```

### Quick Start

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd code
   ```

2. **Start with the final experiments** (recommended)
   ```bash
   cd final/
   jupyter notebook
   ```
   Open any of the main notebooks: `regression/regression.ipynb`, `classification/classification_study.ipynb`, or `attacks/attacks.ipynb`

3. **Explore the toy experiments** (optional)
   ```bash
   cd toyClassification/  # or toyRegression/
   jupyter notebook
   ```

### Running Experiments

Each experiment directory contains self-contained notebooks that can be run sequentially:

1. Navigate to the desired experiment directory
2. Open the Jupyter notebook
3. Run cells in order to reproduce results
4. Results, plots, and trained models will be generated automatically

## Key Findings

- **Epistemic uncertainty** is crucial for understanding model confidence, especially in undersampled regions
- **Deep Ensembles** provide robust uncertainty estimates but at higher computational cost
- **MC-Dropout** offers a practical trade-off between quality and efficiency
- **Jacobian-based methods** show promise for theoretical understanding of uncertainty
- All methods show distinct behaviors under **adversarial attacks**, highlighting robustness concerns

## Project Timeline

This project was developed as part of a Bayesian Machine Learning course:
- **Exploratory phase**: Initial toy experiments to understand methods
- **Development phase**: Implementation and refinement of approaches
- **Final phase**: Comprehensive experiments with reproducible results

## File Organization

- **Jupyter Notebooks** (`.ipynb`): Interactive experiments with visualizations and analysis
- **Python Scripts** (`.py`): Reusable modules for models, training, utilities, and methods
- **Data Files** (`.npy`, `.csv`): Pre-computed datasets and results
- **Training Logs**: Model checkpoints and training history

## Contributing

This is an academic project. For questions or suggestions, please open an issue.

## License

This project is licensed for academic use.

## Acknowledgments

This work was completed as part of the Bayesian Machine Learning course at École Polytechnique, exploring state-of-the-art methods in uncertainty quantification for deep learning.