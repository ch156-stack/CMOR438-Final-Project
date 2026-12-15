"""A one-hidden-layer classifier implemented with NumPy."""

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted, validate_data

from dsm_project.algorithms.student.softmax import _log_probabilities


def neural_loss_gradient(
    x: NDArray,
    targets: NDArray,
    parameters: tuple[NDArray, NDArray, NDArray, NDArray],
    alpha: float,
) -> tuple[float, tuple[NDArray, ...]]:
    """Compute regularized mean cross-entropy and backpropagate it."""
    hidden_weights, hidden_bias, output_weights, output_bias = parameters
    hidden = np.tanh(x @ hidden_weights + hidden_bias)
    log_probs = _log_probabilities(hidden @ output_weights + output_bias)
    rows = np.arange(len(x))
    penalty = np.sum(hidden_weights**2) + np.sum(output_weights**2)
    loss = -log_probs[rows, targets].mean() + alpha / 2 * penalty

    output_delta = np.exp(log_probs)
    output_delta[rows, targets] -= 1
    output_delta /= len(x)
    hidden_delta = (output_delta @ output_weights.T) * (1 - hidden**2)
    return float(loss), (
        x.T @ hidden_delta + alpha * hidden_weights,
        hidden_delta.sum(axis=0),
        hidden.T @ output_delta + alpha * output_weights,
        output_delta.sum(axis=0),
    )


class CompactNeuralClassifier(ClassifierMixin, BaseEstimator):
    """Train a tanh hidden layer and softmax output by batch gradient descent.

    Parameters
    ----------
    width : int
        Number of tanh hidden units.
    alpha : float
        Positive L2 coefficient for layer weights.
    learning_rate : float
        Fixed step size for batch gradient descent.
    steps : int
        Number of full-batch updates.
    random_state : int
        Seed for weight initialization.

    Attributes
    ----------
    classes_ : ndarray
        Sorted labels in probability column order.
    parameters_ : tuple of ndarray
        Hidden weights, hidden bias, output weights, and output bias.
    loss_ : float
        Final regularized training loss.
    """

    def __init__(
        self,
        *,
        width: int = 4,
        alpha: float = 0.05,
        learning_rate: float = 0.1,
        steps: int = 2000,
        random_state: int = 438,
    ) -> None:
        self.width = width
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.steps = steps
        self.random_state = random_state

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit the hidden and output layers by backpropagation.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite numeric features in the expected column order.
        targets : array-like of shape (n_samples,)
            One class label per row.

        Returns
        -------
        self : CompactNeuralClassifier
            Fitted estimator.
        """
        if not isinstance(self.width, int) or self.width < 1:
            raise ValueError("width must be a positive integer")
        if not isinstance(self.steps, int) or self.steps < 1:
            raise ValueError("steps must be a positive integer")
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("alpha must be finite and positive")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        x, y = validate_data(self, features, targets, dtype=float)
        classes, encoded = np.unique(y, return_inverse=True)
        if len(classes) < 2:
            raise ValueError("At least two classes are required")

        rng = np.random.default_rng(self.random_state)
        parameters = (
            rng.normal(0, 1 / np.sqrt(x.shape[1]), size=(x.shape[1], self.width)),
            np.zeros(self.width),
            rng.normal(0, 1 / np.sqrt(self.width), size=(self.width, len(classes))),
            np.zeros(len(classes)),
        )
        for _ in range(self.steps):
            _, gradients = neural_loss_gradient(x, encoded, parameters, self.alpha)
            for parameter, gradient in zip(parameters, gradients, strict=True):
                parameter -= self.learning_rate * gradient

        self.loss_, _ = neural_loss_gradient(x, encoded, parameters, self.alpha)
        if not np.isfinite(self.loss_):
            raise RuntimeError("Neural network optimization produced a nonfinite loss")
        self.classes_ = classes
        self.parameters_ = parameters
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Estimate class probabilities for each row.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite numeric features in the expected column order.

        Returns
        -------
        ndarray of shape (n_samples, n_classes)
            Probabilities in classes_ order.
        """
        check_is_fitted(self, "parameters_")
        x = validate_data(self, features, reset=False, dtype=float)
        hidden_weights, hidden_bias, output_weights, output_bias = self.parameters_
        hidden = np.tanh(x @ hidden_weights + hidden_bias)
        return np.exp(_log_probabilities(hidden @ output_weights + output_bias))

    def predict(self, features: ArrayLike) -> NDArray:
        """Predict one output per row.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite numeric features in the expected column order.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted class labels.
        """
        probabilities = self.predict_proba(features)
        return self.classes_[probabilities.argmax(axis=1)]
