"""Moteur de score : réseau de neurones Keras et vote pondéré de plusieurs modèles."""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from scipy.special import logit

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")  # mêmes résultats d'une machine à l'autre, à l'arrondi près


class KerasClassifier:
    """Réseau dense Keras, avec la même interface que les modèles scikit-learn."""

    def __init__(self, layers=(96, 48), dropout=0.25, l2=1e-4, learning_rate=1e-3, batch_size=512, epochs=25, seed=0):
        self.layers, self.dropout, self.l2 = tuple(layers), dropout, l2
        self.learning_rate, self.batch_size, self.epochs, self.seed = learning_rate, batch_size, epochs, seed
        self.model = None
        self.history: list[float] = []

    def fit(self, z: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> KerasClassifier:
        import keras

        keras.utils.set_random_seed(self.seed)
        stack = [keras.Input((z.shape[1],))]
        for units in self.layers:
            stack += [
                keras.layers.Dense(units, activation="relu", kernel_regularizer=keras.regularizers.L2(self.l2)),
                keras.layers.BatchNormalization(),
                keras.layers.Dropout(self.dropout),
            ]
        self.model = keras.Sequential([*stack, keras.layers.Dense(1, activation="sigmoid")])
        steps = max(1, -(-len(z) // self.batch_size)) * self.epochs
        rate = keras.optimizers.schedules.CosineDecay(self.learning_rate, steps)
        self.model.compile(optimizer=keras.optimizers.Adam(rate), loss="binary_crossentropy")
        weight = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        log = self.model.fit(
            np.asarray(z, "float32"), np.asarray(y, "float32"), sample_weight=weight.astype("float32"),
            batch_size=self.batch_size, epochs=self.epochs, verbose=0,
        )  # fmt: skip
        self.history = [round(float(v), 6) for v in log.history["loss"]]
        return self

    def predict_proba(self, z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, "float32")
        # Appel direct du modèle : plus rapide que `predict` pour une transaction, et utilisable par plusieurs requêtes.
        parts = [np.asarray(self.model(z[i : i + 8192], training=False)) for i in range(0, len(z), 8192)]
        p = np.concatenate(parts).ravel().astype(float) if parts else np.empty(0)
        return np.column_stack([1 - p, p])


@dataclass
class EnsembleClassifier:
    """Moyenne pondérée des probabilités calibrées de chaque modèle."""

    names: list[str]
    models: list
    calibrators: list
    weights: list[float]

    def member_probabilities(self, z: np.ndarray) -> dict[str, np.ndarray]:
        return {
            name: apply_calibration(calibrator, model.predict_proba(z)[:, 1])
            for name, model, calibrator in zip(self.names, self.models, self.calibrators, strict=True)
        }

    def predict_proba(self, z: np.ndarray) -> np.ndarray:
        p = np.average(list(self.member_probabilities(z).values()), axis=0, weights=self.weights)
        return np.column_stack([1 - p, p])


def raw_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(p, 1e-6, 1 - 1e-6)).reshape(-1, 1)


def apply_calibration(calibrator, p: np.ndarray) -> np.ndarray:
    return calibrator.predict_proba(raw_logit(p))[:, 1]


def shapley(predict, x: np.ndarray, reference: np.ndarray, rounds: int, seed: int = 0, chunk: int = 200) -> np.ndarray:
    """Valeurs de Shapley par permutations, face à une opération de référence.

    `predict` reçoit des lignes (tableau d'objets) et rend un score. La somme des contributions d'une
    ligne vaut exactement predict(ligne) - predict(référence). Chaque permutation est aussi parcourue
    à l'envers, ce qui réduit le bruit. `x` a la forme (lignes, groupes) : une case par groupe de variables.
    """
    rng = np.random.default_rng(seed)
    n_groups = x.shape[1]
    orders = [rng.permutation(n_groups) for _ in range(rounds)]
    orders += [o[::-1] for o in orders]
    out = np.zeros(x.shape, float)
    for begin in range(0, len(x), chunk):
        block = x[begin : begin + chunk]
        n = len(block)
        states = np.empty((len(orders), n_groups + 1, n, n_groups), dtype=object)
        for k, order in enumerate(orders):
            current = np.broadcast_to(reference, block.shape).copy()
            states[k, 0] = current
            for step, g in enumerate(order, 1):
                current[:, g] = block[:, g]
                states[k, step] = current
        scores = np.asarray(predict(states.reshape(-1, n_groups)), float).reshape(len(orders), n_groups + 1, n)
        gains = np.diff(scores, axis=1)
        for k, order in enumerate(orders):
            out[begin : begin + n, order] += gains[k].T
    return out / len(orders)
