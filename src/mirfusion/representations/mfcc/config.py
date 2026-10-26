"""Convenções de MFCC: perfil de potência compatível com librosa 0.11.0."""

from dataclasses import dataclass
import math
from typing import Literal


@dataclass(frozen=True)
class MFCCConfig:
    """Parâmetros em samples/Hz; a taxa nativa do áudio é preservada.

    FFT não normalizada, potência |FFT|², log em dB com referência 1 e
    DCT-II ortonormal são fixos nesta versão. C0 é mantido, sem substituição
    por energia. Não há preênfase, liftering, deltas ou normalização cepstral.
    A janela é periódica; win_length=None significa n_fft.
    """

    n_mfcc: int = 20
    n_fft: int = 2048
    hop_length: int = 512
    win_length: int | None = None
    window: Literal["hann", "hamming"] = "hann"
    center: bool = True
    n_mels: int = 128
    fmin: float = 0.0
    fmax: float | None = None
    mel_scale: Literal["slaney", "htk"] = "slaney"
    mel_norm: Literal["slaney"] | None = "slaney"
    amin: float = 1e-10
    top_db: float | None = 80.0

    def __post_init__(self) -> None:
        for name in ("n_mfcc", "n_fft", "hop_length", "n_mels"):
            self._positive_integer(name, getattr(self, name))
        if self.n_fft < 2:
            raise ValueError("n_fft deve ser pelo menos 2.")
        if self.win_length is not None:
            self._positive_integer("win_length", self.win_length)
            if self.win_length > self.n_fft:
                raise ValueError("win_length não pode exceder n_fft.")
        if self.n_mfcc > self.n_mels:
            raise ValueError("n_mfcc não pode exceder n_mels.")
        if not isinstance(self.center, bool):
            raise ValueError("center deve ser booleano.")
        if self.window not in ("hann", "hamming"):
            raise ValueError("window deve ser hann ou hamming.")
        if self.mel_scale not in ("slaney", "htk"):
            raise ValueError("mel_scale deve ser slaney ou htk.")
        if self.mel_norm not in ("slaney", None):
            raise ValueError("mel_norm deve ser slaney ou None.")
        self._nonnegative_finite("fmin", self.fmin)
        self._nonnegative_finite("amin", self.amin)
        if self.amin == 0:
            raise ValueError("amin deve ser positivo.")
        if self.fmax is not None:
            self._nonnegative_finite("fmax", self.fmax)
            if self.fmax <= self.fmin:
                raise ValueError("fmax deve ser maior que fmin.")
        if self.top_db is not None:
            self._nonnegative_finite("top_db", self.top_db)

    @staticmethod
    def _positive_integer(name: str, value: int) -> None:
        if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
            raise ValueError(f"{name} deve ser um inteiro positivo.")

    @staticmethod
    def _nonnegative_finite(name: str, value: float) -> None:
        if (
            not isinstance(value, (int, float)) or isinstance(value, bool)
            or not math.isfinite(value) or value < 0
        ):
            raise ValueError(f"{name} deve ser um número finito não negativo.")
