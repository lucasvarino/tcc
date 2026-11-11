"""Auditoria opcional: crema vs Keras independente e MOVE vs chamada oficial.

Requer pip install -e '.[neural]' e pip install 'keras>=3.12,<4'.
Keras usa backend torch somente neste processo de validação, fora do runtime.
Não faz downloads nem ajusta modelos. Saída é uma auditoria de implementação,
não uma avaliação de desempenho de identificação de versões.
"""

import argparse
from importlib import util
import json
import os
from pathlib import Path
import sys

os.environ["KERAS_BACKEND"] = "torch"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import h5py
import keras
import numpy as np
import torch

from mirfusion.domain.models import Track
from mirfusion.preprocessing import AudioLoader
from mirfusion.representations.neural import MOVEConfig
from mirfusion.representations.neural.crema import CremaPitchModel, cqt_input
from mirfusion.representations.neural.move import MOVEBackend, prepare_move_input
from mirfusion.representations.neural.assets import verify_assets


@keras.saving.register_keras_serializable(package="move_validation")
def legacy_hard_sigmoid(x):
    return keras.ops.clip(.2 * x + .5, 0., 1.)


def keras_reference(path: Path):
    """Reconstrói apenas o head pitch do grafo Keras 2.0.1, sem desserializar código."""
    inputs = keras.Input((None, 216, 1))
    layers = []
    x = inputs
    for layer in (keras.layers.BatchNormalization(epsilon=.001),
                  keras.layers.Conv2D(1, (5, 5), padding="same", activation="relu"),
                  keras.layers.Conv2D(36, (1, 216), activation="relu")):
        layers.append(layer)
        x = layer(x)
    x = keras.ops.squeeze(x, axis=2)
    for _ in range(2):
        layer = keras.layers.Bidirectional(keras.layers.GRU(128, return_sequences=True,
            reset_after=False, recurrent_activation=legacy_hard_sigmoid, implementation=1))
        layers.append(layer)
        x = layer(x)
    head = keras.layers.Dense(12, activation="sigmoid")
    model = keras.Model(inputs, head(x))
    with h5py.File(path) as source:
        def values(layer, names):
            group = source[f"model_weights/{layer}/{layer}"]
            return [np.array(group[name + ":0"]) for name in names]
        layers[0].set_weights(values("batch_normalization_1", ["gamma", "beta", "moving_mean", "moving_variance"]))
        for i in (1, 2):
            layers[i].set_weights(values(f"conv2d_{i}", ["kernel", "bias"]))
        for i in (1, 2):
            layer = layers[i + 2]
            layer.forward_layer.set_weights(values(f"bidirectional_{i}", ["kernel", "recurrent_kernel", "bias"]))
            layer.backward_layer.set_weights(values(f"bidirectional_{i}", ["kernel_1", "recurrent_kernel_1", "bias_1"]))
        head.set_weights(values("chord_pitch", ["kernel", "bias"]))
    model.trainable = False
    return model


def validate(directory: Path, audio_path: Path | None) -> dict:
    hashes = verify_assets(directory)
    backend = MOVEBackend(MOVEConfig(str(directory)))
    crema = CremaPitchModel(directory / "crema-0.1.0.h5")
    reference = keras_reference(directory / "crema-0.1.0.h5")
    rng = np.random.default_rng(42)
    cases = {"random_cqt": rng.uniform(-80, 0, (17, 216)).astype(np.float32)}
    if audio_path is not None:
        audio = AudioLoader().load(Track("validation", audio_path, "validation"))
        # O smoke usa 40s; esta comparação valida também a sequência longa dos GRUs.
        from dataclasses import replace
        audio = replace(audio, samples=audio.samples[:40 * audio.sample_rate])
        cases["audio_cqt_40s"] = cqt_input(audio)
    comparisons = {}
    for name, cqt in cases.items():
        actual = crema.predict(cqt)
        expected = keras.ops.convert_to_numpy(reference(cqt[None, :, :, None], training=False))[0]
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-4)
        comparisons[name] = {"frames": len(cqt), "max_absolute_error": float(np.max(np.abs(actual - expected)))}
    spec = util.spec_from_file_location("official_move_reference", directory / "move_model.py")
    module = util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with torch.random.fork_rng(devices=[]):
        model = module.MOVEModel()
    model.load_state_dict(torch.load(directory / "model_move.pt", weights_only=True, map_location="cpu"))
    model.eval().requires_grad_(False)
    pitch_cases = [rng.uniform(0, 1, (320, 12)).astype(np.float32),
                   rng.uniform(0, 1, (431, 12)).astype(np.float32)]
    embeddings = []
    for pitch in pitch_cases:
        actual = backend.encode_pitch(pitch)
        with torch.inference_mode():
            expected = model(torch.from_numpy(prepare_move_input(pitch)))[0].numpy()
        np.testing.assert_array_equal(actual, expected)
        embeddings.append(actual)
    # A implementação oficial usa norma + norma - 2*produto e clamp(eps).
    a, b = [torch.from_numpy(x) for x in embeddings]
    official_distance = float(torch.clamp(a.square().sum() + b.square().sum() - 2 * a.dot(b), min=1e-12) / len(a))
    actual_distance = float(np.square(embeddings[0].astype(np.float64) - embeddings[1]).mean())
    np.testing.assert_allclose(actual_distance, official_distance, rtol=2e-5, atol=1e-7)
    assert not backend._model.training and not any(p.requires_grad for p in backend._model.parameters())
    return {"assets_sha256": hashes, "backend": backend.provenance, "crema_keras_comparisons": comparisons,
        "move_official_embedding_exact_match": True, "move_cases": [320, 431],
        "distance": actual_distance, "official_distance": official_distance,
        "frozen_eval": True, "keras_version": keras.__version__,
        "limitation": "CQT usa librosa moderno; equivalência ao frontend histórico não foi demonstrada."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/pretrained/move"))
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output já existe")
    result = validate(args.model_dir.resolve(), args.audio.resolve() if args.audio else None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
