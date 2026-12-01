from collections import Counter
from pathlib import Path
import numpy as np

DATA_PATH = Path(__file__).parent.parent / "data" / "names.txt"

def load_names(path):
    names = path.read_text(encoding="utf-8-sig").splitlines()
    return [name.strip().lower() for name in names if name.strip()]

def split_data(names, seed = 42):
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(names))

    n = len(names)
    train_end = int(n * 0.8)
    val_end = int(n * 0.9)

    train_names = [names[i] for i in indices[:train_end]]
    val_names = [names[i] for i in indices[train_end:val_end]]
    test_names = [names[i] for i in indices[val_end:]]

    return train_names, val_names, test_names

def build_vocab(names):
    return sorted(set("".join(names)) | {'.'})

def get_ngrams(names,n):
    ngrams = []

    for name in names:
        appended = "." * (n - 1) + name + "."

        for i in range(len(appended) - n + 1):
            ngrams.append(appended[i:i+n])

    return ngrams

def ngram_prob(context, next_char, counts,
               context_counts, vocab_size, alpha=1.0):

    return (
        (counts[context + next_char] + alpha)
        / (context_counts[context] + alpha * vocab_size)
    )

def generate_name(n, vocab, ngram_counts, context_counts,
    alpha, rng, max_length=30):
    word = "." * (n - 1)

    while len(word) < max_length:
        context = word[-(n - 1):] if n > 1 else ""

        probs = [
            ngram_prob(
                context, char, ngram_counts,
                context_counts, len(vocab), alpha
            )
            for char in vocab
        ]

        next_char = rng.choice(vocab, p=probs)

        if next_char == ".":
            break

        word += next_char

    return word[n - 1:]

def get_context_counts(ngram_counts):
    context_counts = Counter()

    for ngram, count in ngram_counts.items():
        context_counts[ngram[:-1]] += count

    return context_counts

def evaluate_nll(names, n, counts, context_counts,
                 vocab_size, alpha):

    ngrams = get_ngrams(names, n)

    probs = [
        ngram_prob(
            ngram[:-1], ngram[-1], counts,
            context_counts, vocab_size, alpha
        )
        for ngram in ngrams
    ]

    return -np.mean(np.log(probs))

def perplexity(nll):
    return np.exp(nll)


def main(n=3):
    # 1. Load and split data
    names = load_names(DATA_PATH)
    train_names, val_names, test_names = split_data(names)

    vocab = build_vocab(train_names)
    vocab_size = len(vocab)

    alphas = [0.01, 0.1, 1, 10, 100, 1000]

    # 2. Train N-gram model
    counts = Counter(get_ngrams(train_names, n))
    context_counts = get_context_counts(counts)

    # 3. Dataset statistics
    print(f"\n=== {n}-GRAM LANGUAGE MODEL ===")
    print(f"Total names: {len(names)}")
    print(f"Training: {len(train_names)}")
    print(f"Validation: {len(val_names)}")
    print(f"Test: {len(test_names)}")
    print(f"Vocabulary size: {vocab_size}")
    print(f"Unique N-grams: {len(counts)}")
    print(f"Unique contexts: {len(context_counts)}")

    # 4. Hyperparameter tuning
    best_alpha = None
    best_nll = np.inf

    for alpha in alphas:
        train_nll = evaluate_nll(
            train_names, n, counts,
            context_counts, vocab_size, alpha
        )

        val_nll = evaluate_nll(
            val_names, n, counts,
            context_counts, vocab_size, alpha
        )

        print(f"\nAlpha: {alpha}")
        print(f"  Train NLL: {train_nll:.6f}")
        print(f"  Val NLL:   {val_nll:.6f}")
        print(f"  Train PPL: {perplexity(train_nll):.6f}")
        print(f"  Val PPL:   {perplexity(val_nll):.6f}")

        if val_nll < best_nll:
            best_nll = val_nll
            best_alpha = alpha

    # 5. Final test evaluation
    test_nll = evaluate_nll(
        test_names, n, counts,
        context_counts, vocab_size, best_alpha
    )

    test_ppl = perplexity(test_nll)

    print("\n=== FINAL TEST RESULTS ===")
    print(f"N-gram order: {n}")
    print(f"Selected alpha: {best_alpha}")
    print(f"Validation NLL: {best_nll:.6f}")
    print(f"Test NLL: {test_nll:.6f}")
    print(f"Test PPL: {test_ppl:.6f}")

    # 6. Generate names
    rng = np.random.default_rng(123)

    print("\n=== GENERATED NAMES ===")

    for _ in range(20):
        name = generate_name(
            n, vocab, counts,
            context_counts, best_alpha, rng
        )

        print(name)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument("--n", type=int, default=2)

    args = parser.parse_args()

    if args.n < 1:
        parser.error("--n must be at least 1")

    main(n=args.n)
