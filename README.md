# rbf-neural-network-enclosed-boundary-classification

# Learning Enclosed Decision Boundaries with RBF-Based Neural Networks

## 📘 Overview
This repository contains the implementation and analysis for the **Final Project** of **MATH 5384 – Advanced Machine Learning**.

The project investigates binary classification on a synthetically generated two-dimensional dataset where one class is spatially enclosed within another using an irregular nonlinear boundary. The model combines Radial Basis Function (RBF) feature extraction with dense neural network layers to learn smooth enclosed decision boundaries.

Special attention is given to localized feature learning, class imbalance handling, nonlinear geometry, and architectural comparison.

---

## 🎯 Objectives

- Learn nonlinear enclosed decision boundaries
- Apply Radial Basis Function (RBF) transformations
- Initialize RBF centers using k-means clustering
- Handle class imbalance using oversampling
- Compare multiple neural network architectures
- Analyze the effect of the RBF width parameter (\(\gamma\))
- Visualize learned decision boundaries

---

## 📊 Dataset Description

A synthetic two-dimensional dataset was generated with an irregular enclosing geometry.

### Boundary Equation

The enclosing boundary is defined in polar coordinates as:

```math
r(\theta)=1.5+0.35\sin(4\theta)+0.20\cos(3\theta)
```

This creates a nonlinear wavy enclosed structure.

---

### Class Structure

#### Minority Class (C1)

- Samples inside the boundary
- Number of samples:

```math
n_{C1}=300
```

#### Majority Class (C2)

- Samples outside the boundary
- Number of samples:

```math
n_{C2}=900
```

This produces a 1:3 class imbalance.

---

## 🧠 RBF Feature Transformation

The first hidden layer consists of \(k=20\) RBF units.

Each RBF neuron computes:

```math
\phi_j(x)=\exp(-\gamma \|x-c_j\|^2)
```

where:

- \(c_j\) = k-means center
- \(\gamma = 1.5\)

The RBF centers are initialized using k-means clustering on the training data.

---

## 🧠 Neural Network Architecture

The final proposed architecture is:

```text
Input (2)
→ RBF Layer (20)
→ Dense Layer (10, ReLU)
→ Output Layer (1, Sigmoid)
```

### Why Multiple Layers?

- The RBF layer captures localized spatial patterns
- The dense layer integrates multiple local activations
- The sigmoid output produces probabilistic classification

---

## ⚙️ Training Setup

### Loss Function

Binary cross-entropy loss:

```math
L=-\frac{1}{N}\sum_{i=1}^{N}[y_i\log(\hat y_i)+(1-y_i)\log(1-\hat y_i)]
```

### Optimizer

- Adam optimizer
- Learning rate: 0.01
- Maximum iterations: 1000

### Class Imbalance Handling

Random oversampling was applied after the RBF transformation to balance the minority class.

---

## 📈 Key Findings

- The proposed model achieved:
  - Training Accuracy: 99.78%
  - Test Accuracy: 99.00%
  - Perfect Recall for the minority class
- RBF centers effectively captured local spatial geometry
- The dense layer significantly improved boundary integration
- Moderate \(\gamma\) values produced the best generalization
- Deeper architectures showed mild overfitting without improving test accuracy

---

## 🛠️ Technologies Used

- Python
- NumPy
- Scikit-learn
- Matplotlib

---

## 📂 Repository Structure

```text
├── rbf_neural_network.ipynb
├── Final_Project_Report.pdf
├── figures/
├── README.md
└── requirements.txt
```

---

## ▶️ How to Run

```bash
pip install -r requirements.txt
jupyter notebook
```

Run the notebook:

```text
rbf_neural_network.ipynb
```

---

## 📎 Included Contents

- Synthetic dataset generation
- Irregular enclosed geometry construction
- RBF feature transformation
- K-means center initialization
- Neural network training
- Decision boundary visualization
- Architecture comparison
- Class imbalance handling
- Performance evaluation

---

## 👤 Author

**Saroar Jahan Shuba**  
M.S. Computational & Quantitative Methods  
Lamar University
