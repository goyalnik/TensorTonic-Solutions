import numpy as np

def entropy_node(y: list[int]) -> float:
    """
    Returns the Shannon entropy as a Python float.
    """
    if len(y) == 0:
        return 0.0

    _, counts = np.unique(np.asarray(y), return_counts=True)
    p = counts / counts.sum()

    h = -np.sum(p * np.log2(p))
    return max(0.0, float(h))