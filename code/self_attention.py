"""
21-241 Project 12: The Linear Algebra of Self-Attention
A small self-attention layer implemented from scratch with NumPy.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=2, suppress=True)

# ---------------------------------------------------------------
# 1. Sentence and hand-made word vectors (rows of X)
# ---------------------------------------------------------------
words = "the hungry cat chased the small mouse".split()
features = ["det", "adj", "noun", "verb", "animal", "small", "hunger", "motion"]

#              det adj noun verb animal small hunger motion
X = np.array([[1,  0,  0,   0,   0,     0,    0,     0],   # the
              [0,  1,  0,   0,   0,     0,    1,     0],   # hungry
              [0,  0,  1,   0,   1,     0,    1,     0],   # cat
              [0,  0,  0,   1,   0,     0,    0,     1],   # chased
              [1,  0,  0,   0,   0,     0,    0,     0],   # the
              [0,  1,  0,   0,   0,     1,    0,     0],   # small
              [0,  0,  1,   0,   1,     1,    0,     0]],  # mouse
             dtype=float)
n, d = X.shape

# Give every word vector the same length sqrt(d), so no word gets extra
# attention just because its vector is longer.
X = np.sqrt(d) * X / np.linalg.norm(X, axis=1, keepdims=True)


# ---------------------------------------------------------------
# 2. Self-attention
# ---------------------------------------------------------------
def softmax_rows(S):
    """Softmax applied to each row. Subtracting the row max avoids overflow
    and does not change the result."""
    E = np.exp(S - S.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)


def self_attention(X, W_Q, W_K, W_V, scale=True, causal=False):
    Q, K, V = X @ W_Q, X @ W_K, X @ W_V          # matrix multiplication (linear)
    S = Q @ K.T                                   # S[i, j] = q_i . k_j (dot products)
    if scale:
        S = S / np.sqrt(d)
    if causal:                                    # word i may only see words j <= i
        S = np.where(np.tril(np.ones((n, n))) == 1, S, -np.inf)
    A = softmax_rows(S)                           # the nonlinear step; rows sum to 1
    Y = A @ V                                     # weighted averages of value vectors
    return S, A, Y


def show(title, S, A, Y):
    print(f"\n===== {title} =====")
    print("Score matrix QK^T / sqrt(d):\n", S)
    print("Attention weights (softmax):\n", A)
    print("Row sums:", A.sum(axis=1))
    print("Output Y = AV:\n", Y)


def heatmap(ax, A, title):
    ax.imshow(A, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), words, rotation=45, ha="right")
    ax.set_yticks(range(n), words)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{A[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if A[i, j] > 0.5 else "black")
    ax.set_title(title)


# ---------------------------------------------------------------
# 3. Identity weights: Q = K = V = X
# ---------------------------------------------------------------
I = np.eye(d)
print("X =\n", X)
S1, A1, Y1 = self_attention(X, I, I, I)
show("W_Q = W_K = W_V = I", S1, A1, Y1)

# ---------------------------------------------------------------
# 4. Non-identity weights
# ---------------------------------------------------------------
f = {name: k for k, name in enumerate(features)}

# W_Q: row a says what a word with feature a is LOOKING FOR.
W_Q = np.zeros((d, d))
W_Q[f["det"], f["noun"]] = 2      # determiners look for nouns
W_Q[f["adj"], f["noun"]] = 2      # adjectives look for nouns
W_Q[f["verb"], f["noun"]] = 2     # verbs look for nouns
W_Q[f["noun"], f["verb"]] = 2     # nouns look for verbs
W_Q[f["hunger"], f["hunger"]] = 1.5
W_Q[f["small"], f["small"]] = 1.5

# W_K: what a word OFFERS to be found by (keep noun, verb, small, hunger).
W_K = np.diag([0, 0, 1, 1, 0, 1, 1, 0]).astype(float)

# W_V: what a word PASSES ALONG (its meaning features, not its grammar).
W_V = np.diag([0, 0, 0, 0, 1, 1, 1, 1]).astype(float)

print("\nW_Q =\n", W_Q, "\nW_K =\n", W_K, "\nW_V =\n", W_V)
S2, A2, Y2 = self_attention(X, W_Q, W_K, W_V)
show("Designed W_Q, W_K, W_V", S2, A2, Y2)

# ---------------------------------------------------------------
# 5. Extensions: unscaled scores and causal masking
# ---------------------------------------------------------------
S3, A3, Y3 = self_attention(X, W_Q, W_K, W_V, scale=False)
show("Designed weights, unscaled", S3, A3, Y3)
S4, A4, Y4 = self_attention(X, W_Q, W_K, W_V, causal=True)
show("Designed weights, causal mask", S4, A4, Y4)

# A^T is a Markov matrix (columns sum to 1): find its steady state
# with the Power method, as for PageRank.
p = np.ones(n) / n
for _ in range(200):
    p = A2.T @ p
print("\nSteady state of A^T (designed weights):", p)

# ---------------------------------------------------------------
# 6. Heat maps
# ---------------------------------------------------------------
out = Path(__file__).resolve().parent.parent / "figures"
out.mkdir(exist_ok=True)
pairs = {"heatmaps_main": [(A1, "Identity weights"), (A2, "Designed weights")],
         "heatmaps_extensions": [(A3, "Designed, unscaled"), (A4, "Designed, causal mask")]}
for name, panels in pairs.items():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.8))
    for ax, (A, title) in zip(axes, panels):
        heatmap(ax, A, title)
    plt.tight_layout()
    plt.savefig(out / f"{name}.png", dpi=200)
print("\nSaved heat maps to", out)
