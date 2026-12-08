def value_iteration_step(values: list, transitions: list, rewards: list, gamma: float) -> list[float]:
    new_values = []

    for s in range(len(values)):
        best_value = float('-inf')

        for a in range(len(rewards[s])):
            q_value = rewards[s][a]

            for next_state in range(len(values)):
                q_value += gamma * transitions[s][a][next_state] * values[next_state]

            best_value = max(best_value, q_value)

        new_values.append(float(best_value))

    return new_values