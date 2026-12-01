# Bigram Language Model — Conclusion

## Overview

The goal of this project was to implement a character-level bigram language model from scratch using Python and NumPy. The model learns the probability of the next character based only on the current character by counting how often character pairs occur in the training data.

The dataset contains 32,033 names, split into 80% training, 10% validation and 10% test data. Add-alpha smoothing was used to assign non-zero probabilities to unseen bigrams. The smoothing parameter was selected based on validation negative log-likelihood (NLL).

## Results

| Metric | Value |
| --- | ---: |
| Vocabulary size | 27 |
| Unique training bigrams | 620 |
| Selected alpha | 0.1 |
| Training NLL | 2.452942 |
| Validation NLL | 2.451380 |
| Test NLL | 2.469738 |
| Test perplexity | 11.819350 |

Some generated names were `larah`, `hakon`, `sarivaria` and `bila`. The model also generated less realistic names such as `rugrsh` and `allylyohorarrch`.

## Discussion

Without smoothing, unseen bigrams receive a probability of zero, which can lead to infinite NLL on unseen data. Add-alpha smoothing solves this problem by assigning a small probability to every possible next character. However, excessive smoothing makes the probability distribution more uniform and weakens the patterns learned from the training data. Among the tested values, alpha = 0.1 achieved the lowest validation NLL.

The training and validation losses are very close, suggesting that the model generalizes reasonably well under this dataset split. However, this does not mean that it is particularly good at generating realistic names. Its main limitation is that it only sees one previous character, so it cannot learn longer character patterns or maintain the overall structure of a name.

## Conclusion

The bigram model provides a simple baseline for future language models. Despite its limitations, it demonstrates the basic principles of probabilistic language modeling, autoregressive generation, smoothing and model evaluation using NLL and perplexity.

The natural next step is to extend the model to arbitrary N-gram orders and investigate whether increasing the context length improves predictions on unseen data.
