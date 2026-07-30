<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&height=200&section=header&text=GPT-2%20Fine-Tuning&fontSize=70&fontAlignY=35&desc=Causal%20Language%20Modeling%20with%20PyTorch&descAlignY=55&descAlign=50" />
</div>

<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Hugging_Face-FFAA00?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face" />
  <img src="https://img.shields.io/badge/Google_Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Google Colab" />
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
</p>

> An end-to-end Deep Learning pipeline to fine-tune OpenAI's GPT-2 architecture on the **WikiText-103** dataset, adapting its natural language generation capabilities to a formal, highly-structured Wikipedia writing style.

---

## 🧠 Project Overview

GPT-2 is a powerful decoder-only Transformer model that generates text autoregressively (predicting the next token based on previous tokens). However, its base pre-training is generalized across the entire internet. 

The objective of this project was to perform **Causal Language Modeling (CLM)** fine-tuning to shift the model's domain generation style toward formal, encyclopedic knowledge.

### 📊 Dataset Preparation
- **Dataset:** `WikiText-103` (via Hugging Face `datasets` library)
- **Preprocessing:** Removed empty rows and noise, isolating a high-quality subset of **50,000 samples** for computationally efficient GPU training.
- **Tokenization:** Utilized the pretrained `GPT2Tokenizer` with sequence padding and truncation workflows.

---

## ⚙️ Architecture & Training Pipeline

The training loop was implemented from scratch using PyTorch and executed on Google Colab GPUs.

```mermaid
graph LR
    A[WikiText-103 Dataset] -->|Tokenization| B[PyTorch DataLoader]
    B -->|Batched Tensors| C[GPT-2 Transformer Model]
    C -->|Logits| D[Cross-Entropy Loss]
    D -->|Backpropagation| E[AdamW Optimizer]
    E --> C
```

### Technical Implementation:
- **Batching:** Custom `DataLoader` implementation for memory-efficient tensor batching.
- **Optimization:** Utilized **AdamW** (Adam with Weight Decay) to optimize the massive parameter space of the transformer.
- **Loss Function:** Cross-Entropy Loss over the vocabulary distribution.
- **Evaluation Metric:** **Perplexity**, the standard metric for language models (measuring how well the probability model predicts a sample).

---

## 📈 Results & Performance

After training the model for **1 Epoch** on the 50k subset, the pipeline achieved highly stable convergence metrics:

| Metric | Score |
|---|---|
| **Validation Loss** | `3.3689` |
| **Perplexity** | `29.0463` |

A perplexity of ~29 indicates a strong, coherent understanding of the Wikipedia domain structure, demonstrating a successful domain adaptation from the base GPT-2 model.

---

## 🚀 Quick Start

To run this pipeline locally or in Google Colab:

1. **Clone the repository:**
   ```bash
   git clone https://github.com/MohamadAtamneh404/GPT-2-FineTuning.git
   cd GPT-2-FineTuning
   ```

2. **Install dependencies:**
   ```bash
   pip install torch transformers datasets accelerate
   ```

3. **Run the Jupyter Notebook:**
   Open the `.ipynb` file in Google Colab or your local Jupyter environment. Ensure your runtime is set to **GPU** (T4/V100) before executing the training loop cells.

---

## 👥 Authors
This project was developed as the Generative Deep Learning Final Project at Braude College of Engineering (Final Grade: 88.74%).

- **Mohamad Atamleh**
- **Manal Nama**
- **Fatma Dabbah**
