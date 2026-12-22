def gae(rewards: list, values: list, gamma: float, lam: float) -> list:
    """
    Returns the generalized advantage estimate at every timestep.
    """
    # Write code here
    n = len(rewards)

    advantages = [0.0] * n

    next_advantage = 0.0

    # Calculate advantages backwards
    for t in range(n - 1, -1, -1):

        delta = (
            rewards[t]
            + gamma * values[t + 1]
            - values[t]
        )

        advantage = delta + gamma * lam * next_advantage

        advantages[t] = advantage

        next_advantage = advantage

    return advantages
