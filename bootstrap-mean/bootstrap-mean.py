import numpy as np

def bootstrap_mean(x: list, n_bootstrap: int = 1000, ci: float = 0.95, seed: int = 0) -> dict:
    """
    Returns a dictionary with bootstrap_mean, lower, and upper.
    """
    # Write code here
    # Convert list into NumPy array
    x = np.array(x)

    # Initialize random number generator
    rng = np.random.default_rng(seed)

    # Generate bootstrap samples with replacement
    indices = rng.integers(0, len(x), size=(n_bootstrap, len(x)))

    samples = x[indices]

    # Calculate mean of each bootstrap sample
    means = np.mean(samples, axis=1)

    # Calculate confidence interval
    alpha = (1 - ci) / 2

    lower = np.quantile(means, alpha)
    upper = np.quantile(means, 1 - alpha)

    # Return results
    return {
        "bootstrap_mean": float(np.mean(means)),
        "lower": float(lower),
        "upper": float(upper)
    }