# N-gram Language Model — Conclusion

## Overview

This project extends the original character-level bigram language model to support arbitrary N-gram orders. Instead of predicting the next character using only the previous character, the model can use the previous N-1 characters as context.

The implementation uses counters for N-gram and context frequencies and calculates smoothed probabilities directly, avoiding the need for a dense probability matrix whose size grows exponentially with N.

The same dataset of 32,033 names and the same 80/10/10 train, validation and test split were used to make the results comparable with the original bigram model. Models from unigram to 5-gram were evaluated, with the smoothing parameter selected separately for each order based on validation NLL.

## Results

| Model | Context length | Best alpha | Train NLL | Val NLL | Test NLL | Test PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unigram | 0 | 0.01 | 2.8223 | 2.8147 | 2.8342 | 17.02 |
| Bigram | 1 | 0.1 | 2.4529 | 2.4514 | 2.4697 | 11.82 |
| Trigram | 2 | 0.1 | 2.1867 | 2.2242 | 2.2309 | 9.31 |
| **4-gram** | **3** | **0.1** | **1.9190** | **2.0979** | **2.1048** | **8.21** |
| 5-gram | 4 | 0.1 | 1.7539 | 2.1444 | 2.1526 | 8.61 |

The 4-gram model achieved the lowest validation NLL among the tested configurations. Its test perplexity was approximately 30.6% lower than that of the original bigram model. The generalized bigram also reproduced the original bigram's test results exactly, providing a useful sanity check for the refactoring.

## Discussion

Increasing the context length from zero to three characters consistently improved validation performance. With more context, the model can learn longer character patterns and make better-informed predictions.

However, increasing the order to five reduced training NLL while increasing validation NLL. This suggests that the model starts to overfit and that longer contexts suffer from data sparsity. The number of unique training contexts illustrates this problem:

| Model | Unique contexts | Validation − training NLL |
| --- | ---: | ---: |
| Unigram | 1 | -0.0076 |
| Bigram | 27 | -0.0016 |
| Trigram | 595 | 0.0375 |
| 4-gram | 5,440 | 0.1789 |
| 5-gram | 20,268 | 0.3906 |

As the context becomes more specific, the same amount of training data is distributed across more contexts. Many of these contexts occur rarely or not at all, making their probability estimates less reliable.

The generated names also illustrate the difference between the models:

| Model | Example outputs |
| --- | --- |
| Unigram | `hnulusasnapsbi`, `ilnfc` |
| Bigram | `larah`, `hakon`, `sarivaria` |
| Trigram | `bryanon`, `amiyah`, `jaya` |
| 4-gram | `hanna`, `jeyleigh`, `saliyah` |
| 5-gram | `maelee`, `rosael`, `maikanwgvxmfvetqyfumfdmod` |

The 5-gram model occasionally generated long, random-looking sequences. A likely explanation is that add-alpha smoothing produces a uniform distribution over the vocabulary whenever the entire context is unseen. Sampling from this distribution can lead to further unseen contexts, causing generation to drift away from realistic names. This explanation was not verified by tracing the specific generated sequences.

A possible improvement would be backoff or interpolation, allowing the model to use information from shorter contexts rather than relying entirely on a uniform distribution when the longer context is unseen.

## Conclusion

The experiment demonstrates the trade-off between context length and data sparsity in statistical language models. More context improves predictions up to a point, but increasing the context further can hurt generalization when there is not enough training data.

For this dataset and the tested smoothing values, the 4-gram model provides the best balance between context length and generalization. This does not imply that 4-grams are universally optimal; the best order depends on the dataset, vocabulary and smoothing method.

The results also motivate moving towards neural language models, which use learned representations and shared parameters rather than estimating a separate distribution for every context.