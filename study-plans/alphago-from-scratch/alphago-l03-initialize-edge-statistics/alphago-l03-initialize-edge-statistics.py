import numpy as np

def initialize_mcts_edges(policy_logits: np.ndarray, legal_mask: np.ndarray) -> dict:
    """
    Returns: N as an int64 array; W, Q, and P as float64 arrays in a dictionary.
    """
    logits = np.asarray(policy_logits, dtype=np.float64)
    mask = np.asarray(legal_mask, dtype=bool)
    n = logits.shape[0]

    P = np.zeros(n, dtype=np.float64)
    if mask.any():
        legal = logits[mask]                  # boolean indexing returns a copy
        exp = np.exp(legal - legal.max())     # subtract largest legal logit m
        P[mask] = exp / exp.sum()

    return {
        "N": np.zeros(n, dtype=np.int64),
        "W": np.zeros(n, dtype=np.float64),
        "Q": np.zeros(n, dtype=np.float64),
        "P": P,
    }
