# Gradient Descent from Scratch (Pure Python)

This repository contains a "Raw Python" implementation of the Gradient Descent algorithm for Linear Regression. Unlike most implementations, this project uses NO third-party libraries—not even NumPy. It relies entirely on Python's built-in data types and math modules.

---

## 🚀 Overview

The goal of this project is to demystify the optimization process in Machine Learning by removing the abstraction of high-performance libraries. By using only standard Python, the logic of weight updates, error calculation, and data iteration is completely transparent.

### Key Features
* **Zero Dependencies**: No `numpy`, `pandas`, or `sklearn`. 
* **Pure Python Logic**: All mathematical operations (summations, gradients, and mean squared error) are implemented using Python lists and loops.
* **Educational Focus**: Perfect for understanding how data flows through an optimization algorithm at the most granular level.
* **Linear Regression**: Predicts a continuous value (e.g., Salary) based on an input feature (e.g., Years of Experience).

## 🛠️ Installation & Requirements

Since this project uses no external math libraries, you only need Python installed.

1. **Clone the repository**:
   git clone https://github.com/HoualefAkram/gradient_descent_from_scratch.git
   cd gradient_descent_from_scratch

2. **Requirements**:
   - Python 3.x

---

## 💻 Logic Breakdown (Pure Python)

In this implementation, the following core ML components are built manually:

1. **Hypothesis Function**: 
   A simple function `y = m*x + b` calculated for each element in a Python list.

2. **Cost Function (MSE)**:
   A manual loop that calculates the sum of squared differences:
   Error = sum([(actual - predicted)**2 for actual, predicted in zip(y, y_pred)]) / len(y)

3. **Gradient Calculation**:
   Calculates the partial derivatives for the slope (m) and intercept (b) by iterating through the dataset manually to find the "direction" of steepest descent.

4. **Parameter Update**:
   Updates weights using:
   weight = weight - (learning_rate * gradient)

---

## 🧠 Why No NumPy?

While NumPy is faster for large datasets, building this from scratch without it proves that:
- You don't need complex libraries to understand the core principles of AI.
- You have a full grasp of the iterative summation process.
- You can implement algorithms in constrained environments where third-party packages are not available.

---


## 📜 License

Distributed under the MIT License.

**Author:** [Houalef Akram](https://github.com/HoualefAkram)
