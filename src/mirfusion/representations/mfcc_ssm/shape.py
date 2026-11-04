"""SSM euclidiana normalizada e redimensionamento bilinear exato nos pontos usados."""

import numpy as np
from scipy.spatial.distance import cdist


def resized_ssm(points: np.ndarray, size: int) -> np.ndarray:
    """Recebe (frames, coeficientes). Equivale a construir a SSM inteira e
    interpolá-la bilinearmente com cantos alinhados, sem antialiasing.

    O centro usa todos os pontos; só as distâncias selecionadas são calculadas.
    """
    if points.ndim != 2 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("Bloco requer pelo menos dois pontos finitos.")
    if type(size) is not int or size < 2:
        raise ValueError("size deve ser inteiro >=2.")
    positions = np.linspace(0, len(points) - 1, size)
    lower = np.floor(positions).astype(int)
    upper = np.minimum(lower + 1, len(points) - 1)
    used = np.unique(np.concatenate([lower, upper]))
    selected = points[used].astype(np.float64) - points.mean(axis=0)
    norms = np.linalg.norm(selected, axis=1, keepdims=True)
    selected = np.divide(selected, norms, out=np.zeros_like(selected), where=norms > 0)
    distances = cdist(selected, selected, metric="euclidean")
    lo, hi = np.searchsorted(used, lower), np.searchsorted(used, upper)
    fraction = positions - lower
    left = 1 - fraction
    return (distances[np.ix_(lo, lo)] * left[:, None] * left[None, :]
            + distances[np.ix_(hi, lo)] * fraction[:, None] * left[None, :]
            + distances[np.ix_(lo, hi)] * left[:, None] * fraction[None, :]
            + distances[np.ix_(hi, hi)] * fraction[:, None] * fraction[None, :])


def pack_symmetric(image: np.ndarray) -> np.ndarray:
    """Triângulo superior, fora da diagonal multiplicado por sqrt(2).

    Distância L2 dos vetores preserva a norma de Frobenius das imagens.
    """
    if image.ndim != 2 or image.shape[0] != image.shape[1]:
        raise ValueError("Imagem deve ser quadrada.")
    rows, columns = np.triu_indices(image.shape[0])
    return image[rows, columns] * np.where(rows == columns, 1., np.sqrt(2.))
