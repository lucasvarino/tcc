"""Fusão supervisionada de scores nomeados com regressão logística L2."""

from collections.abc import Sequence, Mapping
from pathlib import Path
import warnings

import joblib
import numpy as np
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from mirfusion.domain.models import FusionInput
from .mean import MeanFusion, batch_values
from .normalization import finite_score


class LogisticRegressionFusion:
    name = "logistic_regression"

    def __init__(self, feature_order: Sequence[str], C: float = 1.0,
                 max_iter: int = 1000, random_state: int = 42,
                 class_weight: str | None = None) -> None:
        self.feature_order = MeanFusion(feature_order).feature_order
        C = finite_score(C)
        if C <= 0 or type(max_iter) is not int or max_iter < 1:
            raise ValueError("C deve ser positivo e max_iter inteiro positivo.")
        if type(random_state) is not int or not 0 <= random_state < 2**32:
            raise ValueError("random_state deve ser inteiro entre 0 e 2**32-1.")
        if class_weight not in (None, "balanced"):
            raise ValueError("class_weight deve ser null ou balanced.")
        self.parameters = dict(C=C, max_iter=max_iter, random_state=random_state, class_weight=class_weight)
        self._fitted = None

    def _values(self, input: FusionInput) -> list[float]:
        if set(input.scores) != set(self.feature_order):
            raise ValueError("Inputs disponíveis divergem de feature_order.")
        return [input.scores[name] for name in self.feature_order]

    def fit(self, inputs: Sequence[FusionInput], labels: np.ndarray) -> None:
        values = np.array([self._values(input) for input in inputs], dtype=np.float64)
        self._fit_matrix(values,labels)

    def fit_scores(self, scores: Mapping[str, np.ndarray], labels: np.ndarray) -> None:
        values=batch_values(self.feature_order,scores)
        if values[0].ndim!=1:
            raise ValueError("Treino requer vetores de scores por branch.")
        self._fit_matrix(np.column_stack(values),labels)

    def _fit_matrix(self, values: np.ndarray, labels: np.ndarray) -> None:
        labels = np.asarray(labels)
        if labels.shape != (len(values),) or set(np.unique(labels)) != {0, 1}:
            raise ValueError("Treino requer labels binários com ambas as classes.")
        model = LogisticRegression(solver="lbfgs", **self.parameters)
        # Não persistir como concluído um ajuste que não convergiu.
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model.fit(values, labels)
        self._fitted = {"coefficients": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
                        "classes": model.classes_.tolist(), "n_iter": int(model.n_iter_[0])}

    def predict_score(self, input: FusionInput) -> float:
        if self._fitted is None:
            raise ValueError("Fusão ainda não ajustada.")
        return finite_score(expit(np.dot(self._values(input), self._fitted["coefficients"]) + self._fitted["intercept"]))

    def predict_scores(self, scores: Mapping[str, np.ndarray]) -> np.ndarray:
        if self._fitted is None:
            raise ValueError("Fusão ainda não ajustada.")
        values = batch_values(self.feature_order, scores)
        logits = self._fitted["intercept"] + sum(coefficient * value for coefficient, value
            in zip(self._fitted["coefficients"], values))
        return expit(logits)

    def state(self) -> dict:
        if self._fitted is None:
            raise ValueError("Fusão ainda não ajustada.")
        return {"strategy": self.name, "feature_order": list(self.feature_order),
                "parameters": dict(self.parameters), "fitted": {**self._fitted,
                "coefficients": list(self._fitted["coefficients"]), "classes": list(self._fitted["classes"])}}

    @classmethod
    def from_state(cls, state: dict) -> "LogisticRegressionFusion":
        if set(state) != {"strategy", "feature_order", "parameters", "fitted"} or state["strategy"] != cls.name:
            raise ValueError("Estado de regressão logística inválido.")
        result = cls(state["feature_order"], **state["parameters"])
        fitted = state["fitted"]
        if (set(fitted) != {"coefficients", "intercept", "classes", "n_iter"}
                or len(fitted["coefficients"]) != len(result.feature_order)
                or fitted["classes"] != [0, 1] or type(fitted["n_iter"]) is not int or fitted["n_iter"] < 1):
            raise ValueError("Parâmetros aprendidos inválidos.")
        coefficients = [finite_score(value) for value in fitted["coefficients"]]
        result._fitted = {**fitted, "coefficients": coefficients, "classes": [0, 1],
                          "intercept": finite_score(fitted["intercept"])}
        return result

    def save(self, path: Path) -> None:
        with Path(path).open("xb") as stream:
            joblib.dump(self.state(), stream)
