# DS201 · Deep Learning for Data Science

## Introduction

This repository contains five PyTorch labs completed for DS201 at the University
of Information Technology (UIT – VNUHCM).

## Labs

### Lab01 · Handwritten digit classification

- Built and compared one-layer and three-layer MLPs on the MNIST dataset.
- Trained both models with SGD and evaluated their performance overall and by digit.
  [Lab01 notebook](Lab01/24520689.ipynb)

### Lab02 · Vietnamese food classification

- Trained CNNs to classify 21 types of Vietnamese food on VinaFood21.
- Compared average and max pooling in LeNet-5 and trained a reduced GoogLeNet
  with three Inception blocks.
- Trained ResNet-18 from scratch with and without data augmentation.
- Compared feature extraction and full fine-tuning with a pretrained ResNet-50.
  [Lab02 guide](Lab02/README.md)

### Lab03 · Recurrent models for Vietnamese NLP

- Trained five-layer LSTM and GRU models for sentiment classification on UIT-VSFC
  and compared them with a TF-IDF and logistic regression baseline.
- Trained a five-layer BiLSTM for named entity recognition on PhoNER.
  [Lab03 notebook](Lab03/24520689.ipynb)

### Lab04 · English-to-Vietnamese translation

- Built a three-layer LSTM encoder–decoder and trained three variants using no
  attention, Luong attention, or Bahdanau attention.
- Compared translation quality using ROUGE-L and BLEU.
  [Lab04 report](Lab04/RESULTS.md)

### Lab05 · Transformer encoders for Vietnamese NLP

- Trained a three-layer Transformer encoder to classify review domains on
  UIT-ViOCD.
- Trained a separate three-layer Transformer encoder for syllable-level named
  entity recognition on PhoNER_COVID19. [Lab05 notebook](Lab05/Lab5-BaiLam.ipynb)
