"""Inferência do head chord_pitch do crema 0.1.0 com pesos HDF5 oficiais.

Equações do GRU Keras 2.0.1: hard_sigmoid=clip(.2*x+.5), reset-before,
ordem z/r/h. Não usa torch.nn.GRU, cujas equações são diferentes.
Frontend modernizado: librosa 0.11 CQT; não implica equivalência ao librosa 0.5.
Referências: bmcfee/crema, tag 0.1.0; bmcfee/pumpp, tag 0.3.2.
"""

from pathlib import Path

import numpy as np

from mirfusion.domain.models import AudioArtifact


def cqt_input(audio: AudioArtifact) -> np.ndarray:
    import librosa

    # O frontend próprio recebe o PCM; a reamostragem não recupera banda perdida.
    y = np.mean(audio.samples, axis=1, dtype=np.float32)
    if audio.sample_rate != 44100:
        y = librosa.resample(y, orig_sr=audio.sample_rate, target_sr=44100, res_type="soxr_hq")
    frames = len(y) // 4096
    if frames < 1:
        raise ValueError("crema requer ao menos um frame de 4096 samples a 44,1 kHz.")
    spectrum = librosa.cqt(y, sr=44100, hop_length=4096, fmin=librosa.note_to_hz("C1"),
                           n_bins=216, bins_per_octave=36, tuning=0.0, res_type="soxr_hq")
    spectrum = librosa.util.fix_length(spectrum, size=frames, axis=1)
    return librosa.amplitude_to_db(np.abs(spectrum), ref=np.max, top_db=80).T.astype(np.float32)


class CremaPitchModel:
    def __init__(self, path: Path) -> None:
        import h5py
        import torch

        self.weights = {}
        with h5py.File(path, "r") as source:
            def read(name, value):
                if isinstance(value, h5py.Dataset):
                    self.weights[name] = torch.from_numpy(np.array(value))
            source["model_weights"].visititems(read)

    def weight(self, layer: str, name: str):
        return self.weights[f"{layer}/{layer}/{name}:0"]

    def gru(self, sequence, layer: str, backward: bool = False):
        import torch

        suffix = "_1" if backward else ""
        kernel = self.weight(layer, "kernel" + suffix)
        recurrent = self.weight(layer, "recurrent_kernel" + suffix)
        projected = sequence @ kernel + self.weight(layer, "bias" + suffix)
        hidden = torch.zeros(128, dtype=sequence.dtype)
        output = []
        indices = range(len(sequence) - 1, -1, -1) if backward else range(len(sequence))
        for index in indices:
            x_z, x_r, x_h = projected[index].chunk(3)
            z = torch.clamp(.2 * (x_z + hidden @ recurrent[:, :128]) + .5, 0, 1)
            r = torch.clamp(.2 * (x_r + hidden @ recurrent[:, 128:256]) + .5, 0, 1)
            candidate = torch.tanh(x_h + (r * hidden) @ recurrent[:, 256:])
            hidden = z * hidden + (1 - z) * candidate
            output.append(hidden)
        if backward:
            output.reverse()
        return torch.stack(output)

    def predict(self, cqt: np.ndarray) -> np.ndarray:
        import torch
        from torch.nn import functional as F

        if cqt.ndim != 2 or cqt.shape[1] != 216 or cqt.shape[0] < 1 or not np.isfinite(cqt).all():
            raise ValueError("crema CQT deve ser uma matriz finita (frames, 216).")
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(cqt, dtype=np.float32))[None, None]
            layer = "batch_normalization_1"
            x = (x - self.weight(layer, "moving_mean")) / torch.sqrt(self.weight(layer, "moving_variance") + .001)
            x = x * self.weight(layer, "gamma") + self.weight(layer, "beta")
            for layer, padding in (("conv2d_1", 2), ("conv2d_2", 0)):
                kernel = self.weight(layer, "kernel").permute(3, 2, 0, 1)
                x = F.relu(F.conv2d(x, kernel, self.weight(layer, "bias"), padding=padding))
            x = x[0, :, :, 0].T
            for layer in ("bidirectional_1", "bidirectional_2"):
                x = torch.cat((self.gru(x, layer), self.gru(x, layer, backward=True)), dim=1)
            return torch.sigmoid(x @ self.weight("chord_pitch", "kernel") + self.weight("chord_pitch", "bias")).numpy()
