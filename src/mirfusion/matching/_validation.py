"""Validação compartilhada de identidade, proveniência e formato."""

import numpy as np

from mirfusion.domain.models import RepresentationArtifact


def validate_pair(query: RepresentationArtifact, candidate: RepresentationArtifact) -> None:
    if (
        query.representation_name != candidate.representation_name
        or query.representation_version != candidate.representation_version
    ):
        raise ValueError("Representações devem ter o mesmo nome e versão.")
    # O hash existente inclui PCM e shape: difere legitimamente entre faixas.
    # Compara a configuração declarada sem os campos específicos da gravação.
    configurations = []
    for artifact in (query, candidate):
        configuration = artifact.metadata.get("configuration")
        if configuration is not None and not isinstance(configuration, dict):
            raise ValueError("metadata.configuration deve ser um dicionário.")
        configurations.append(None if configuration is None else {
            key: value for key, value in configuration.items()
            if key not in ("input_shape", "input_pcm_checksum")
        })
    if configurations[0] != configurations[1]:
        raise ValueError("Configurações de extração/preprocessing incompatíveis.")
    axes = [artifact.metadata.get("axes") for artifact in (query, candidate)]
    if axes[0] != axes[1]:
        raise ValueError("Metadados dos eixos incompatíveis.")


def sequence_values(artifact: RepresentationArtifact, time_axis: int) -> np.ndarray:
    if artifact.values.ndim != 2:
        raise ValueError("Sequências devem ser matrizes de duas dimensões.")
    axes = artifact.metadata.get("axes")
    if axes is not None:
        if not isinstance(axes, list) or len(axes) != 2:
            raise ValueError("metadata.axes deve declarar os dois eixos.")
        if "frame" in axes and axes[time_axis] != "frame":
            raise ValueError("time_axis não corresponde ao eixo frame declarado.")
    # Forma consumida pelo DTW: (features, frames).
    return np.moveaxis(artifact.values.astype(np.float64), time_axis, 1)


def validate_time_axis(time_axis: int) -> None:
    if not isinstance(time_axis, int) or isinstance(time_axis, bool) or time_axis not in (0, 1):
        raise ValueError("time_axis deve ser 0 ou 1.")


def pair_metadata(query: RepresentationArtifact, candidate: RepresentationArtifact) -> dict:
    return {
        "representation_version": query.representation_version,
        "query_extractor_config_hash": query.extractor_config_hash,
        "candidate_extractor_config_hash": candidate.extractor_config_hash,
        "query_audio_checksum": query.audio_checksum,
        "candidate_audio_checksum": candidate.audio_checksum,
    }
