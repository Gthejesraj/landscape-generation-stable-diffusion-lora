# Stable Diffusion LoRA Fine-Tuning for Landscapes

This project is Part 2 of a second Generative AI coursework lab built in a Kaggle-style competition format. The goal was to fine-tune a Stable Diffusion workflow with LoRA adapters on a landscape image dataset.

## Overview

The notebook prepares a landscape dataset, creates train/validation/test splits, applies image preprocessing and augmentation, configures LoRA adapters for the diffusion model, trains the model, plots training curves, generates landscape images, and evaluates image quality.

## What I Built

- Selected and prepared a landscape-focused image generation dataset.
- Built train/validation/test splits with preprocessing for diffusion training.
- Configured LoRA fine-tuning for Stable Diffusion components.
- Added a training loop with validation loss tracking and early stopping.
- Generated sample landscape images from text prompts.
- Evaluated generated outputs with image-quality metrics.

## Results

The recorded lab run used a dataset split of 1,600 training images, 200 validation images, and 200 test images. Training reached a best validation loss of approximately `0.1125` before early stopping.

## Project Structure

```text
.
├── Part2.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

Datasets, generated images, model checkpoints, and LoRA adapter weights are excluded because they are large generated artifacts.

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook Part2.ipynb
```

A CUDA GPU is strongly recommended for fine-tuning.
