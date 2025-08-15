import numpy as np
from typing import Optional, Union
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LinearRegression:
    """
    Linear Regression model implemented from scratch using the Normal Equation.

    Attributes:
        fit_intercept (bool): Whether to calculate the intercept for the model.
        theta_ (Optional[np.ndarray]): Parameters learned after fitting.
    """

    def __init__(self, fit_intercept: bool = True):
        """
        Initialize the LinearRegression model.

        Args:
            fit_intercept (bool): Whether to add an intercept term to the model.
        """
        self.fit_intercept = fit_intercept
        self.theta_: Optional[np.ndarray] = None

    def _add_intercept(self, X: np.ndarray) -> np.ndarray:
        """Add intercept column to feature matrix if enabled."""
        if self.fit_intercept:
            intercept = np.ones((X.shape[0], 1))
            return np.hstack((intercept, X))
        return X

    def fit(self, X: np.ndarray, y: Union[np.ndarray, list]) -> "LinearRegression":
        """
        Fit the model to the data using the Normal Equation.

        Args:
            X (np.ndarray): Feature matrix of shape (n_samples, n_features).
            y (np.ndarray or list): Target vector of shape (n_samples,).

        Returns:
            self
        """
        X = np.asarray(X)
        y = np.asarray(y).reshape(-1, 1)

        X_b = self._add_intercept(X)

        logger.info("Fitting Linear Regression model...")
        try:
            self.theta_ = np.linalg.pinv(X_b.T @ X_b) @ X_b.T @ y
            logger.info("Model fitted successfully.")
        except np.linalg.LinAlgError as e:
            logger.error(f"Linear algebra error during fitting: {e}")
            raise

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict target values using the learned linear model.

        Args:
            X (np.ndarray): Feature matrix of shape (n_samples, n_features).

        Returns:
            np.ndarray: Predictions of shape (n_samples,).
        """
        if self.theta_ is None:
            raise ValueError("Model is not fitted yet.")

        X_b = self._add_intercept(X)
        predictions = X_b @ self.theta_
        return predictions.flatten()

    def score(self, X: np.ndarray, y: Union[np.ndarray, list]) -> float:
        """
        Compute R^2 score (coefficient of determination).

        Args:
            X (np.ndarray): Feature matrix.
            y (np.ndarray or list): True target values.

        Returns:
            float: R^2 score.
        """
        y_true = np.asarray(y).flatten()
        y_pred = self.predict(X)

        u = np.sum((y_true - y_pred) ** 2)
        v = np.sum((y_true - np.mean(y_true)) ** 2)

        return 1 - u / v
