import math

def gaussian_naive_bayes(X_train: list, y_train: list, X_test: list) -> list:
    """
    Returns a predicted class label for every test sample.
    """
    # Write code here
    epsilon = 1e-9

    classes = set(y_train)
    n = len(y_train)

    # Step 1: Calculate mean, variance and prior for each class
    stats = {}

    for c in classes:
        class_data = [
            X_train[i]
            for i in range(n)
            if y_train[i] == c
        ]

        count = len(class_data)
        prior = count / n

        means = []
        variances = []

        for j in range(len(X_train[0])):

            values = [row[j] for row in class_data]

            mean = sum(values) / count

            variance = sum(
                (x - mean) ** 2 for x in values
            ) / count

            means.append(mean)
            variances.append(variance + epsilon)

        stats[c] = (prior, means, variances)

    # Step 2: Predict each test sample
    predictions = []

    for sample in X_test:

        best_class = None
        best_probability = float('-inf')

        for c in classes:

            prior, means, variances = stats[c]

            log_probability = math.log(prior)

            for j in range(len(sample)):

                mean = means[j]
                variance = variances[j]
                x = sample[j]

                log_probability += (
                    -0.5 * math.log(2 * math.pi * variance)
                    - ((x - mean) ** 2) / (2 * variance)
                )

            if log_probability > best_probability:
                best_probability = log_probability
                best_class = c

        predictions.append(best_class)

    return predictions