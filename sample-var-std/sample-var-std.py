import numpy as np

def sample_var_std(x: list) -> dict:
    """
    Returns a dictionary with variance and standard_deviation.
    """
    # Write code here
    # Convert list into NumPy array
    x = np.array(x, dtype=float)

    # Calculate sample mean
    mean = np.mean(x)

    # Calculate squared deviations
    squared_deviations = (x - mean) ** 2

    # Calculate sample variance (Bessel's correction)
    variance = np.sum(squared_deviations) / (len(x) - 1)

    # Calculate standard deviation
    standard_deviation = np.sqrt(variance)

    return {
        "variance": float(variance),
        "standard_deviation": float(standard_deviation)
    }
