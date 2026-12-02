"""Word tokenization and vocabulary for the small neural text models."""

import re
from collections import Counter

import numpy as np


PAD_ID = 0
UNK_ID = 1
TOKEN_PATTERN = r"\w+(?:['’]\w+)*"


def tokenize(text):
    return re.findall(TOKEN_PATTERN, str(text).lower())


def fit_vocabulary(texts, max_features=10000):
    if max_features < 2:
        raise ValueError("Vocabulary must have room for PAD and UNK")
    counts = Counter(token for text in texts for token in tokenize(text))
    # Sort ties alphabetically for a reproducible vocabulary.
    ranked = sorted(counts, key=lambda token: (-counts[token], token))
    vocabulary = {"<PAD>": PAD_ID, "<UNK>": UNK_ID}
    for token in ranked[:max_features - 2]:
        vocabulary[token] = len(vocabulary)
    return vocabulary


def encode_texts(texts, vocabulary, max_length=64):
    if max_length < 1:
        raise ValueError("max_length must be positive")
    encoded = np.full((len(texts), max_length), PAD_ID, dtype=np.int64)
    truncated = unknown = total = 0
    for i, text in enumerate(texts):
        tokens = tokenize(text)
        truncated += int(len(tokens) > max_length)
        ids = [vocabulary.get(token, UNK_ID) for token in tokens[:max_length]] or [UNK_ID]
        encoded[i, :len(ids)] = ids
        unknown += ids.count(UNK_ID)
        total += len(ids)
    return encoded, {
        "examples": len(texts),
        "truncated_examples": truncated,
        "non_padding_tokens": total,
        "unknown_tokens": unknown,
        "unknown_token_rate": unknown / total if total else 0.0,
    }
