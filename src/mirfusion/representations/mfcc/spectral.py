"""Etapas explícitas de MFCC, usando apenas operações numéricas do NumPy.

    Base conceitual: Davis e Mermelstein (1980), DOI 10.1109/TASSP.1980.1163420.
    Convenções discretas: librosa 0.11.0 (core.convert, filters.mel,
    core.spectrum.stft/power_to_db e feature.mfcc). Não chama essas funções.
    Ver docs/representations/mfcc.md para fórmulas e diferenças entre variantes.
"""

import numpy as np

from .config import MFCCConfig


def _hz_to_mel(frequencies: np.ndarray, scale: str) -> np.ndarray:
    if scale == "htk":
        return 2595.0 * np.log10(1.0 + frequencies / 700.0)
    mels = frequencies / (200.0 / 3.0)
    logarithmic = frequencies >= 1000.0
    mels[logarithmic] = 15.0 + np.log(frequencies[logarithmic] / 1000.0) / (np.log(6.4) / 27.0)
    return mels


def _mel_to_hz(mels: np.ndarray, scale: str) -> np.ndarray:
    if scale == "htk":
        return 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    frequencies = (200.0 / 3.0) * mels
    logarithmic = mels >= 15.0
    frequencies[logarithmic] = 1000.0 * np.exp((np.log(6.4) / 27.0) * (mels[logarithmic] - 15.0))
    return frequencies


def _mel_filterbank(config: MFCCConfig, sample_rate: int) -> np.ndarray:
    """Triângulos avaliados em Hz nos bins reais da rFFT, sem arredondar vértices."""
    fmax = sample_rate / 2.0 if config.fmax is None else config.fmax
    if not 0 <= config.fmin < fmax <= sample_rate / 2.0:
        raise ValueError("Limites Mel devem satisfazer 0 <= fmin < fmax <= Nyquist.")
    limits = _hz_to_mel(np.array([config.fmin, fmax]), config.mel_scale)
    edges = _mel_to_hz(np.linspace(limits[0], limits[1], config.n_mels + 2), config.mel_scale)
    frequencies = np.fft.rfftfreq(config.n_fft, d=1.0 / sample_rate)
    widths = np.diff(edges)
    lower = (frequencies[None, :] - edges[:-2, None]) / widths[:-1, None]
    upper = (edges[2:, None] - frequencies[None, :]) / widths[1:, None]
    filters = np.maximum(0.0, np.minimum(lower, upper))
    if config.mel_norm == "slaney":
        filters *= (2.0 / (edges[2:] - edges[:-2]))[:, None]
    if np.any(np.max(filters, axis=1) == 0):
        raise ValueError("Filtros Mel vazios: aumente n_fft ou reduza n_mels/ajuste os limites.")
    return filters


def _analysis_window(config: MFCCConfig) -> np.ndarray:
    """Janela periódica, centralizada com zeros dentro do frame da FFT."""
    length = config.n_fft if config.win_length is None else config.win_length
    if length == 1:
        window = np.ones(1)
    else:
        phase = 2.0 * np.pi * np.arange(length) / length
        if config.window == "hann":
            window = 0.5 - 0.5 * np.cos(phase)
        else:
            window = 0.54 - 0.46 * np.cos(phase)
    left = (config.n_fft - length) // 2
    return np.pad(window, (left, config.n_fft - length - left))


def _power_spectrum(signal: np.ndarray, config: MFCCConfig) -> np.ndarray:
    """STFT unilateral sem ganho 1/N ou duplicação de bins interiores."""
    if config.center:
        signal = np.pad(signal, (config.n_fft // 2, config.n_fft // 2))
    if signal.size < config.n_fft:
        raise ValueError("Áudio menor que n_fft com center=False; habilite center ou reduza n_fft.")
    frames = np.lib.stride_tricks.sliding_window_view(signal, config.n_fft)[::config.hop_length]
    spectrum = np.fft.rfft(frames * _analysis_window(config), axis=1)
    return (np.abs(spectrum) ** 2).T


def _power_to_db(power: np.ndarray, config: MFCCConfig) -> np.ndarray:
    """10*log10, referência 1, piso absoluto e clipping global opcional."""
    decibels = 10.0 * np.log10(np.maximum(config.amin, power))
    decibels -= 10.0 * np.log10(max(config.amin, 1.0))
    if config.top_db is not None:
        decibels = np.maximum(decibels, decibels.max() - config.top_db)
    return decibels


def _dct_basis(n_mfcc: int, n_mels: int) -> np.ndarray:
    """DCT-II ortonormal: C0 com 1/sqrt(M), demais com sqrt(2/M)."""
    coefficients = np.arange(n_mfcc)[:, None]
    bands = np.arange(n_mels)[None, :]
    basis = np.cos(np.pi * coefficients * (bands + 0.5) / n_mels) * np.sqrt(2.0 / n_mels)
    basis[0] /= np.sqrt(2.0)
    return basis


def _compute_mfcc(signal: np.ndarray, config: MFCCConfig, filters: np.ndarray) -> np.ndarray:
    mel_power = filters @ _power_spectrum(signal, config)
    return _dct_basis(config.n_mfcc, config.n_mels) @ _power_to_db(mel_power, config)
