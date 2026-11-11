"""Adaptador do MOVE oficial, sem copiar o código AGPL para o núcleo."""

from importlib import util
from importlib.metadata import version
from pathlib import Path

import numpy as np

from mirfusion.domain.models import AudioArtifact
from .assets import CREMA_REVISION, MOVE_REVISION, verify_assets
from .config import MOVEConfig
from .crema import CremaPitchModel, cqt_input


def prepare_move_input(pitch: np.ndarray, short_audio: str = "reject") -> np.ndarray:
    """(frames,12) → (1,1,23,frames); campo receptivo mínimo de 320 frames."""
    if (pitch.ndim != 2 or pitch.shape[1] != 12 or pitch.shape[0] < 1
            or not np.isfinite(pitch).all() or np.any(pitch < 0) or np.any(pitch > 1)):
        raise ValueError("crema-PCP deve ter formato (frames, 12), com valores em [0,1].")
    if short_audio not in ("reject", "zero_pad"):
        raise ValueError("Política short_audio desconhecida.")
    if len(pitch) < 320:
        if short_audio == "reject":
            raise ValueError("MOVE requer 320 frames (~29,73 s). Use áudio maior ou short_audio=zero_pad explicitamente.")
        pitch = np.pad(pitch, ((0, 320 - len(pitch)), (0, 0)))
    return np.ascontiguousarray(np.concatenate((pitch.T, pitch.T[:11]), axis=0)[None, None], dtype=np.float32)


class MOVEBackend:
    def __init__(self, config: MOVEConfig) -> None:
        self.config = config
        self.directory = Path(config.model_dir)
        self.hashes = verify_assets(self.directory)
        try:
            import torch
            import h5py  # noqa: F401
        except ImportError as error:
            raise ValueError("MOVE requer dependências opcionais: pip install -e '.[neural]'.") from error
        self.provenance = {"model": "MOVE-16000", "move_revision": MOVE_REVISION,
            "crema_revision": CREMA_REVISION, "assets_sha256": self.hashes,
            "frontend": "crema-0.1.0-pitch-modern-cqt-v1", "frozen": True,
            "distance": "squared_euclidean_divided_by_dimension", "embedding_size": 16000,
            "sample_rate": 44100, "hop_length": 4096,
            "versions": {name: version(name) for name in ("torch", "h5py", "librosa", "numpy", "soxr")}}
        # Pesos carregados somente na primeira extração: cache não instancia redes.
        self._model = None
        self._crema = None

    def _load(self) -> None:
        import torch

        if self._model is None:
            verify_assets(self.directory)
            spec = util.spec_from_file_location("mirfusion_external_move", self.directory / "move_model.py")
            module = util.module_from_spec(spec)
            spec.loader.exec_module(module)
            # A inicialização aleatória do construtor oficial não altera o RNG do experimento.
            with torch.random.fork_rng(devices=[]):
                model = module.MOVEModel(emb_size=16000, sum_method=4, final_activation=3)
            state = torch.load(self.directory / "model_move.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            model.eval().requires_grad_(False)
            self._crema = CremaPitchModel(self.directory / "crema-0.1.0.h5")
            self._model = model

    def encode_pitch(self, pitch: np.ndarray) -> np.ndarray:
        import torch

        self._load()
        data = prepare_move_input(pitch, self.config.short_audio)
        with torch.inference_mode():
            return self._model(torch.from_numpy(data))[0].numpy().copy()

    def encode(self, audio: AudioArtifact) -> np.ndarray:
        # Recusa mudanças dos arquivos mesmo se ocorrerem após o build.
        verify_assets(self.directory)
        self._load()
        return self.encode_pitch(self._crema.predict(cqt_input(audio)))
