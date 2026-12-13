# Neural Network from Scratch - Character Level MLP (Makemore)

> A complete implementation of a Character-Level Multi Layer Perceptron (MLP) built completely from scratch using only PyTorch tensors and automatic differentiation.

This project is part of my journey through **Andrej Karpathy's Neural Networks: Zero to Hero** series where the objective is **not simply to train a neural network, but to understand every mathematical operation happening inside it.**

---

# Table of Contents

- Overview
- Motivation
- Project Goal
- Dataset
- How the Dataset is Built
- Train / Validation / Test Split
- Model Architecture
- Embedding Layer
- Hidden Layer
- Output Layer
- Forward Pass
- Loss Function
- Backpropagation
- Parameter Update
- Learning Rate Schedule
- Training Process
- Sampling
- Project Structure
- Installation
- Running the Project
- Results
- Generated Names
- Concepts Learned
- Future Improvements
- References

---

# Overview

This repository contains two language models trained on a dataset of names.

1. Bigram Language Model
2. Multi Layer Perceptron Language Model

Both models predict the next character given previous characters.

Unlike large language models, this project focuses on understanding the building blocks behind modern deep learning.

---

# Motivation

Instead of treating neural networks as black boxes, this project explores:

- How characters become numbers
- How numbers become vectors
- How vectors become predictions
- How gradients update parameters
- How neural networks actually learn

Everything is intentionally kept simple.

---

# Project Goal

Given previous characters,

```
...
```

predict the next character.

Example

```
Input Context

...
```

↓

Predict

```
e
```

Context becomes

```
..e
```

↓

Predict

```
m
```

Context becomes

```
.em
```

↓

Predict

```
m
```

Continue until

```
.
```

is generated.

---

# Dataset

The project uses

```
names.txt
```

which contains thousands of human names.

Example

```
emma
olivia
liam
noah
ava
```

Every name ends with a special token

```
.
```

representing the end of a word.

---

# Vocabulary

The dataset contains

- 26 lowercase letters
- 1 special token

```
.
```

Total vocabulary size

```
27
```

Characters are converted into integers.

Example

```
a -> 1
b -> 2
...
z -> 26
. -> 0
```

---

# Building the Dataset

The model does **not** learn entire words.

Instead, every word is converted into multiple training examples.

Suppose

```
emma
```

becomes

```
... -> e
..e -> m
.em -> m
emm -> a
mma -> .
```

Every row becomes one training example.

---

# Block Size

This model remembers

```
3
```

previous characters.

Therefore

```
block_size = 3
```

Context

```
c a t
```

↓

Predict

```
s
```

---

# Dataset Construction

The function

```python
build_dataset()
```

creates two tensors.

```
X
```

Input contexts.

```
Y
```

Correct next character.

Example

| X | Y |
|---|---|
| ... | e |
| ..e | m |
| .em | m |
| emm | a |
| mma | . |

---

# Train Validation Test Split

The dataset is randomly shuffled.

```
80%
```

Training

```
10%
```

Validation

```
10%
```

Testing

Training data is used for learning.

Validation data checks generalization.

Testing data is untouched until the end.

---

# Model Architecture

The network consists of

```
Input

↓

Embedding Layer

↓

Flatten

↓

Hidden Layer

↓

tanh

↓

Output Layer

↓

Softmax

↓

Probability Distribution
```

---

# Embedding Layer

Instead of representing characters using integers,

each character is represented using a learned vector.

Embedding matrix

```
27 × 10
```

Every character becomes

```
10
```

numbers.

---

# Why Embeddings?

Integers have no semantic meaning.

```
a = 1
z = 26
```

does not imply

```
z
```

is greater than

```
a
```

Embeddings allow similar characters to learn similar vector representations.

---

# Input Representation

Since

```
block_size = 3
```

each input becomes

```
3 × 10
```

embedding vectors.

After flattening

```
30
```

features are sent into the neural network.

---

# Hidden Layer

Weights

```
30 × 200
```

Bias

```
200
```

Activation

```
tanh
```

This allows the model to learn nonlinear relationships.

---

# Why tanh?

Without nonlinear activation,

multiple linear layers collapse into one linear transformation.

Nonlinear activations allow the network to learn complex patterns.

---

# Output Layer

The hidden layer outputs

```
200
```

features.

These are transformed into

```
27
```

logits.

One logit for every possible character.

---

# Softmax

Logits are converted into probabilities.

Example

```
a : 0.05
b : 0.01
c : 0.62
d : 0.11
...
```

All probabilities sum to

```
1
```

---

# Loss Function

The project uses

```
Cross Entropy Loss
```

Cross entropy measures how different the predicted probability distribution is from the correct answer.

Lower loss means better predictions.

---

# Backpropagation

PyTorch automatically computes gradients.

```
loss.backward()
```

calculates

```
∂Loss
──────
∂Parameter
```

for every trainable parameter.

---

# Parameters Learned

The model learns

- Character embeddings
- Hidden layer weights
- Hidden layer biases
- Output layer weights
- Output layer biases

Everything is optimized together.

---

# Gradient Reset

Before every iteration

```python
p.grad = None
```

removes gradients from the previous iteration.

Otherwise gradients would accumulate.

---

# Parameter Update

Gradient Descent

```
parameter = parameter - learning_rate × gradient
```

This slowly moves parameters toward lower loss.

---

# Learning Rate Schedule

The model starts with

```
0.1
```

After

```
100000
```

iterations

the learning rate becomes

```
0.01
```

Large learning rates learn quickly.

Smaller learning rates fine tune the solution.

---

# Mini Batch Training

Instead of using the entire dataset,

only

```
32
```

examples are selected every iteration.

Benefits

- Faster
- Less memory
- Slight randomness improves optimization

---

# Training Loop

Each iteration performs

1. Sample batch
2. Lookup embeddings
3. Forward pass
4. Compute loss
5. Backpropagation
6. Update parameters

Repeat

```
200000
```

times.

---

# Sampling

After training,

the model generates completely new names.

Starting context

```
...
```

↓

Predict next character

↓

Append prediction

↓

Slide context

↓

Repeat

↓

Stop when

```
.
```

is predicted.

---

# Project Structure

```
makemore-scratch/

├── README.md
├── names.txt
├── requirements.txt
├── bigram_model.py
└── MLP.py
```

---

# Installation

Clone the repository

```bash
git clone https://github.com/<your-username>/makemore-scratch.git
```

Move into the project

```bash
cd makemore-scratch
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Running

Train the MLP

```bash
python MLP.py
```

Run the Bigram Model

```bash
python bigram_model.py
```

---

# Example Output

```
jyn
zem
rayllu
breidi
chy
jundi
wil
daigh
```

These names never existed in the training dataset.

They are generated character by character.

---

# What I Learned

During this project I learned

- Character embeddings
- Context windows
- Vocabulary creation
- Dataset generation
- Tensor indexing
- Matrix multiplication
- Hidden layers
- tanh activation
- Softmax
- Cross Entropy
- Backpropagation
- Automatic differentiation
- Gradient Descent
- Learning Rate Scheduling
- Mini Batch Training
- Sampling
- Neural Network training pipeline

---

# Future Improvements

Possible next steps

- Batch Normalization
- Better weight initialization
- Deeper neural networks
- Learning rate decay
- Dropout
- Residual connections
- Transformer architecture
- GPT style decoder
- Beam search sampling

---

# References

- Andrej Karpathy — Neural Networks: Zero to Hero
- Makemore
- PyTorch Documentation
- CS231n Stanford
- Deep Learning by Ian Goodfellow

---

# Acknowledgements

Special thanks to **Andrej Karpathy** for creating one of the best educational deep learning series available online.

This repository is my implementation while learning every concept from first principles rather than treating neural networks as black boxes.

---

# License

This project is released under the MIT License.

Feel free to fork, modify, and experiment.

---

## Author

**Vedant Thorbole**

Computer Engineering Student

Learning AI by building everything from scratch.

*"Don't just use neural networks. Understand them."*