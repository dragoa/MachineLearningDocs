---
title: Machine Learning & PyTorch Notes
---

A practical collection of notes on machine learning and deep learning with PyTorch. Start with the fundamentals, follow the model-building workflow, then explore how to evaluate and improve models.

## Suggested learning path

1. Understand [[PyTorch/Getting Started/Why PyTorch?|why PyTorch]] and the [[PyTorch/Getting Started/Building Blocks of Neural Networks|building blocks of neural networks]].
2. See the steps of a [[PyTorch/Getting Started/Machine Learning Pipelines|machine learning pipeline]], and why networks need [[PyTorch/Getting Started/Activation Functions|activation functions]].
3. Learn how to work with [[PyTorch/Getting Started/Tensor|tensors]], then follow the [[PyTorch/Getting Started/PyTorch Data Pipeline|data pipeline]] and the [[PyTorch/Getting Started/PyTorch Model Pipeline|model pipeline]] to prepare data, train a model, and evaluate it. A [[PyTorch/Getting Started/Loss Function|loss function]] measures how wrong the predictions are.
4. Explore [[PyTorch/Hyperparameter Optimization/Hyperparameter Optimization|hyperparameter optimization]], its [[PyTorch/Hyperparameter Optimization/Metrics/Accuracy|evaluation metrics]], and strategies for tuning models.
5. Work with images using [[PyTorch/Working with Images/Introduction to TorchVision|TorchVision]].
6. Move on to language models with the [[Transformers and Language Models/Lecture 1 - Transformers|Transformer]], and see how it became the [[Transformers and Language Models/Lecture 2 - Large Language Models|LLMs]] we use today and [[Transformers and Language Models/Lecture 3 - LLM Training|how they are trained]].

## PyTorch

### Getting started

Foundational notes on PyTorch, neural networks, data, and training:

- [[PyTorch/Getting Started/Why PyTorch?|Why PyTorch?]] — What makes PyTorch's dynamic, Python-like approach useful for building and debugging deep learning models.
- [[PyTorch/Getting Started/Building Blocks of Neural Networks|Building Blocks of Neural Networks]] — Neurons, how they learn, and how they combine into layers and networks.
- [[PyTorch/Getting Started/Machine Learning Pipelines|Machine Learning Pipelines]] — The stages from data ingestion through deployment, illustrated with a simple neural-network example.
- [[PyTorch/Getting Started/Activation Functions|Activation Functions]] — ReLU, sigmoid, and tanh, and how nonlinear activations help neural networks learn complex patterns.
- [[PyTorch/Getting Started/Tensor|Tensor]] — Tensor shapes and data types, creating and reshaping tensors, indexing, math, and broadcasting.
- [[PyTorch/Getting Started/PyTorch Data Pipeline|PyTorch Data Pipeline]] — Using transforms, datasets, and data loaders to prepare and serve data in batches.
- [[PyTorch/Getting Started/PyTorch Model Pipeline|PyTorch Model Pipeline]] — Defining models with `nn.Module`, writing training loops, and evaluating model performance.
- [[PyTorch/Getting Started/Loss Function|Loss Function]] — How loss measures prediction error, with examples including mean squared error and cross-entropy.
- [[PyTorch/Getting Started/Optimizer & Gradients|Optimizer & Gradients]] — A starting point for optimizer and gradient notes, with links to Adam, SGD, and optimization topics.

### Hyperparameter optimization

Notes on choosing model and training settings, measuring results, and improving performance:

- [[PyTorch/Hyperparameter Optimization/Hyperparameter Optimization|Hyperparameter Optimization]] — An overview of evaluation metrics, schedulers, tuning, flexible architectures, and model efficiency.

#### Evaluation metrics

- [[PyTorch/Hyperparameter Optimization/Metrics/Accuracy|Accuracy]] — The proportion of predictions that are correct.
- [[PyTorch/Hyperparameter Optimization/Metrics/Precision|Precision]] — How many positive predictions are correct; useful when false positives are costly.
- [[PyTorch/Hyperparameter Optimization/Metrics/Recall|Recall]] — How many actual positive cases are found; useful when false negatives are costly.
- [[PyTorch/Hyperparameter Optimization/Metrics/F1 Score|F1 Score]] — A harmonic-mean balance of precision and recall, especially useful for imbalanced datasets.

#### Hyperparameters

- [[PyTorch/Hyperparameter Optimization/Hyperparameters/Architectural Hyperparameters|Architectural Hyperparameters]] — Tuning network depth, layer width, filters, and activation functions.
- [[PyTorch/Hyperparameter Optimization/Hyperparameters/Training Hyperparameters|Training Hyperparameters]] — Optimizers and batch size, including their effects on training and convergence.
- [[PyTorch/Hyperparameter Optimization/Hyperparameters/Regularization|Regularization]] — Techniques for reducing overfitting, including weight decay, dropout, early stopping, and batch normalization.
- [[PyTorch/Hyperparameter Optimization/Hyperparameters/Weight decay|Weight decay]] — How an L2 penalty discourages large model weights and how to set it in a PyTorch optimizer.

#### In practice

- [[PyTorch/Hyperparameter Optimization/Real World Examples|Real World Examples]] — Applying classification metrics and model-selection considerations to medical diagnosis, spam, fraud, and image classification.
- [[PyTorch/Hyperparameter Optimization/Learning Rate Schedulers|Learning Rate Schedulers]] — StepLR, ReduceLROnPlateau, and CosineAnnealingLR, with guidance on when to step each scheduler.
- [[PyTorch/Hyperparameter Optimization/Flexible CNN Architecture|Flexible CNN Architecture]] — Building a configurable CNN and using Optuna to search for useful hyperparameter settings.

### Working with images

Notes on computer vision with TorchVision:

- [[PyTorch/Working with Images/Introduction to TorchVision|Introduction to TorchVision]] — Transforms, data augmentation, utility functions, datasets, and models at a glance.
- [[PyTorch/Working with Images/TorchVision Datasets|TorchVision Datasets]] — Loading pre-built, custom, and fake datasets.
- [[PyTorch/Working with Images/TorchVision Models|TorchVision Models]] — Classifying an image with a pre-trained ResNet50 and reading its class names.
- [[PyTorch/Working with Images/TorchVision Transfer Learning and Fine Tuning|TorchVision Transfer Learning and Fine Tuning]] — To be written.
- [[PyTorch/Working with Images/TorchVision Utility Functions|TorchVision Utility Functions]] — To be written.

### Reference notes

Short notes and entry points for core PyTorch building blocks:

- [[_Extras/PyTorch Docs/PyTorch Docs|PyTorch Docs]] — An entry point to the notes on PyTorch modules, datasets, transforms, and data loaders.
- [[PyTorch Module|PyTorch Module]] — Reference note for PyTorch's `nn.Module` model-building abstraction.
- [[PyTorch Dataset|PyTorch Dataset]] — Reference note for representing and retrieving individual data samples.
- [[PyTorch DataLoader|PyTorch DataLoader]] — Reference note for batching and iterating over dataset samples.
- [[PyTorch Transforms|PyTorch Transforms]] — Reference note for preprocessing and transforming data.

## Transformers and language models

Notes based on the Stanford CME 295 course:

- [[Transformers and Language Models/Lecture 1 - Transformers|Lecture 1 - Transformers]] — From raw text to the Transformer: tokenization, embeddings, attention, the full architecture, and the tricks used to train it.
- [[Transformers and Language Models/Lecture 2 - Large Language Models|Lecture 2 - Large Language Models]] — From the Transformer to modern LLMs: model families, scaling laws, mixture of experts, faster attention, decoding, and prompting.
- [[Transformers and Language Models/Lecture 3 - LLM Training|Lecture 3 - LLM Training]] — From random weights to an assistant that reasons: pretraining, finetuning and LoRA, RLHF and DPO, GRPO, and distillation.
- [[Transformers and Language Models/Lecture 4 - Reinforcement Learning|Lecture 4 - Reinforcement Learning]] — How a score can train a model: policy gradients, PPO, GRPO, and on-policy distillation.
