import math

def gaussian_kernel(size: int, sigma: float) -> list:
    """
    Returns a square two-dimensional list.
    """
    center = size // 2
    two_sigma_sq = 2 * sigma ** 2

    kernel = [
        [
            math.exp(-((i - center) ** 2 + (j - center) ** 2) / two_sigma_sq)
            for j in range(size)
        ]
        for i in range(size)
    ]

    total = sum(sum(row) for row in kernel)

    return [[value / total for value in row] for row in kernel]