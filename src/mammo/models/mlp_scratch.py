"""Réseau de neurones from scratch en numpy (repris de neural_network_from_scratch.ipynb).

Format : X de forme (n_features, n_samples), y de forme (1, n_samples).
"""

import numpy as np
from tqdm import tqdm


def sigmoid(Z):

    Z = np.clip(Z, -500, 500)

    return 1 / (1 + np.exp(-Z))


def initialisation(dimensions):

    parametres = {}
    C = len(dimensions)

    for c in range(1, C):

        parametres["W" + str(c)] = (
            np.random.randn(dimensions[c], dimensions[c - 1])
            * np.sqrt(1 / dimensions[c - 1])
        )

        parametres["b" + str(c)] = np.zeros((dimensions[c], 1))

    return parametres


def forward_propagation(X, parametres):

    activations = {"A0": X}

    C = len(parametres) // 2

    for c in range(1, C + 1):

        Z = (
            parametres["W" + str(c)].dot(activations["A" + str(c - 1)])
            + parametres["b" + str(c)]
        )

        activations["A" + str(c)] = sigmoid(Z)

    return activations


def back_propagation(y, activations, parametres):

    m = y.shape[1]
    C = len(parametres) // 2

    dZ = activations["A" + str(C)] - y

    gradients = {}

    for c in reversed(range(1, C + 1)):

        gradients["dW" + str(c)] = (1 / m) * np.dot(
            dZ,
            activations["A" + str(c - 1)].T
        )

        gradients["db" + str(c)] = (1 / m) * np.sum(
            dZ,
            axis=1,
            keepdims=True
        )

        if c > 1:

            dZ = (
                np.dot(parametres["W" + str(c)].T, dZ)
                * activations["A" + str(c - 1)]
                * (1 - activations["A" + str(c - 1)])
            )

    return gradients


def update(gradients, parametres, learning_rate):

    C = len(parametres) // 2

    for c in range(1, C + 1):

        parametres["W" + str(c)] = (
            parametres["W" + str(c)]
            - learning_rate * gradients["dW" + str(c)]
        )

        parametres["b" + str(c)] = (
            parametres["b" + str(c)]
            - learning_rate * gradients["db" + str(c)]
        )

    return parametres


def log_loss(y, A):

    eps = 1e-15
    m = y.shape[1]

    return (-1 / m) * np.sum(
        y * np.log(A + eps)
        + (1 - y) * np.log(1 - A + eps)
    )


def accuracy(y, y_pred):

    return np.mean(y == y_pred)


# Correction : predict / predict_proba n'existaient que dans modèles_différents.ipynb,
# neural_network_from_scratch.ipynb plantait avec NameError.
def predict_proba(X, parametres):

    C = len(parametres) // 2

    activations = forward_propagation(X, parametres)

    return activations["A" + str(C)]


def predict(X, parametres):

    return predict_proba(X, parametres) >= 0.5


def neural_network(
    X,
    y,
    hidden_layers=(64, 32),
    learning_rate=0.01,
    n_iter=500,
    critere=1e-7,
    seed=0
):
    """Entraîne le réseau. Renvoie (parametres, historique).

    Correction : la courbe n'est plus tracée ici (voir
    mammo.evaluation.visualization.plot_history) et on renvoie l'historique.
    """

    np.random.seed(seed)

    dimensions = list(hidden_layers)
    dimensions.insert(0, X.shape[0])
    dimensions.append(y.shape[0])

    parametres = initialisation(dimensions)

    train_loss = []
    train_acc = []

    C = len(parametres) // 2

    for i in tqdm(range(n_iter)):

        activations = forward_propagation(X, parametres)

        # Correction : loss et accuracy calculées à partir des activations déjà
        # obtenues, au lieu de refaire un forward complet avec predict()
        # (le calcul de chaque itération était doublé).
        A_final = activations["A" + str(C)]
        loss = log_loss(y, A_final)
        acc = accuracy(y, A_final >= 0.5)

        gradients = back_propagation(y, activations, parametres)

        parametres = update(gradients, parametres, learning_rate)

        train_loss.append(loss)
        train_acc.append(acc)

        if i > 0 and abs(train_loss[i] - train_loss[i - 1]) < critere:
            print("Arrêt anticipé à l'itération", i)
            break

    return parametres, {"loss": train_loss, "accuracy": train_acc}
