"""Validação offline de todo Covers80, separando equivalência e testes de etapas.

Uso: python scripts/validate_mfcc.py --output results/mfcc-validation
Referências são dependências do extra test, não do extractor em produção.
"""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import subprocess
import time
from typing import Any

import numpy as np

from mirfusion.datasets import Covers80Dataset
from mirfusion.preprocessing import AudioLoader
from mirfusion.representations import MFCCConfig, MFCCExtractor
from mirfusion.representations.mfcc.spectral import _dct_basis, _power_spectrum


def comparison(actual: np.ndarray, expected: np.ndarray) -> dict[str, Any]:
    """Erro relativo global evita dividir coeficientes individualmente por zero."""
    rtol, atol = 1e-10, 1e-9
    if actual.shape != expected.shape:
        return {"passed": False, "actual_shape": list(actual.shape), "expected_shape": list(expected.shape)}
    if not np.isfinite(actual).all() or not np.isfinite(expected).all():
        return {"passed": False, "reason": "non_finite_values"}
    difference = np.abs(actual - expected)
    maximum = float(difference.max())
    scale = float(np.abs(expected).max())
    reference_rms = float(np.sqrt(np.mean(expected ** 2)))
    rmse = float(np.sqrt(np.mean(difference ** 2)))
    return {
        "passed": bool(np.allclose(actual, expected, rtol=rtol, atol=atol)),
        "shape": list(actual.shape), "values_compared": int(actual.size),
        "maximum_absolute_error": maximum, "rmse": rmse,
        "relative_max_error_global": maximum / scale if scale else None,
        "normalized_rmse": rmse / reference_rms if reference_rms else None,
        "maximum_tolerance_ratio": float(np.max(difference / (atol + rtol * np.abs(expected)))),
        "reference_max_absolute_value": scale,
    }


def librosa_reference(signal: np.ndarray, sample_rate: int, config: MFCCConfig) -> np.ndarray:
    import librosa

    mel = librosa.feature.melspectrogram(
        y=signal, sr=sample_rate, n_fft=config.n_fft, hop_length=config.hop_length,
        win_length=config.win_length, window=config.window, center=config.center,
        pad_mode="constant", power=2.0, n_mels=config.n_mels,
        fmin=config.fmin, fmax=config.fmax, htk=config.mel_scale == "htk",
        norm=config.mel_norm, dtype=np.float64,
    )
    return librosa.feature.mfcc(
        S=librosa.power_to_db(mel, ref=1.0, amin=config.amin, top_db=config.top_db),
        n_mfcc=config.n_mfcc, dct_type=2, norm="ortho", lifter=0,
    )


def other_reference_checks(signal: np.ndarray, sample_rate: int) -> dict[str, dict[str, Any]]:
    """Certifica etapas compartilhadas, sem declarar equivalência de variantes.

    PSF: framing/Hann/potência/DCT do projeto, banco quantizado da referência,
    log natural e potência 1/N como a referência; descarta apenas o frame final
    preenchido por PSF quando ele não é completo.

    SpeechPy: DCT do projeto sobre as energias da referência; separadamente,
    STFT do projeto contra framing/potência da referência com Hann e ganho 1/N.
    Seu framing retorna menos frames; compara todos os frames que ela retorna.
    Não certifica o banco Mel do projeto como equivalente ao de SpeechPy/PSF.
    """
    import python_speech_features as psf
    import speechpy
    from scipy.signal import get_window

    config = MFCCConfig(n_mfcc=20, n_mels=40, center=False, top_db=None)
    power = _power_spectrum(signal, config) / config.n_fft
    basis = _dct_basis(config.n_mfcc, config.n_mels)
    filters = psf.get_filterbanks(
        nfilt=config.n_mels, nfft=config.n_fft, samplerate=sample_rate,
        lowfreq=50, highfreq=sample_rate / 2,
    )
    energies = filters @ power
    manual = basis @ np.log(np.where(energies == 0, np.finfo(float).eps, energies))
    expected = psf.mfcc(
        signal, samplerate=sample_rate, winlen=config.n_fft / sample_rate,
        winstep=config.hop_length / sample_rate, numcep=config.n_mfcc,
        nfilt=config.n_mels, nfft=config.n_fft, lowfreq=50,
        highfreq=sample_rate / 2, preemph=0, ceplifter=0, appendEnergy=False,
        winfunc=lambda length: get_window("hann", length, fftbins=True),
    ).T
    checks = {"python_speech_features_shared_core": comparison(manual, expected[:, :manual.shape[1]])}
    checks["python_speech_features_shared_core"]["reference_total_frames"] = expected.shape[1]
    checks["python_speech_features_shared_core"]["reference_tail_frames_excluded"] = expected.shape[1] - manual.shape[1]
    del expected, energies, manual

    speechpy_params = {
        "sampling_frequency": sample_rate, "frame_length": config.n_fft / sample_rate,
        "frame_stride": config.hop_length / sample_rate, "num_filters": config.n_mels,
        "fft_length": config.n_fft, "low_frequency": 50, "high_frequency": sample_rate / 2,
    }
    energies, _ = speechpy.feature.mfe(signal, **speechpy_params)
    expected = speechpy.feature.mfcc(signal, num_cepstral=config.n_mfcc, dc_elimination=False, **speechpy_params).T
    checks["speechpy_dct"] = comparison(basis @ np.log(energies).T, expected)
    del energies, expected

    frames = speechpy.processing.stack_frames(
        signal, sampling_frequency=sample_rate, frame_length=config.n_fft / sample_rate,
        frame_stride=config.hop_length / sample_rate,
        filter=lambda length: get_window("hann", length, fftbins=True), zero_padding=False,
    )
    expected_power = speechpy.processing.power_spectrum(frames, config.n_fft).T
    checks["speechpy_framing_window_power"] = comparison(power[:, :expected_power.shape[1]], expected_power)
    checks["speechpy_framing_window_power"]["manual_tail_frames_excluded"] = power.shape[1] - expected_power.shape[1]
    return checks


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run(dataset_root: Path, output: Path) -> dict[str, Any]:
    # Falha antes de ler áudios se uma referência estiver ausente ou em outra versão.
    required = {"librosa": "0.11.0", "python_speech_features": "0.6", "speechpy": "2.4"}
    for package, expected_version in required.items():
        if version(package) != expected_version:
            raise ValueError(f"{package} deve estar na versão {expected_version}.")
    if output.exists():
        raise FileExistsError(f"Diretório de saída já existe: {output}; escolha uma nova execução.")
    dataset = Covers80Dataset(dataset_root)
    tracks = tuple(dataset.tracks())
    if len(tracks) != 160 or len(dataset.groups()) != 80:
        raise ValueError("A validação exige Covers80 completo: 160 faixas em 80 obras.")
    output.mkdir(parents=True)
    (output / "features").mkdir()
    dataset.save_manifest(output / "dataset-manifest.json")
    config = MFCCConfig()
    extractor, loader = MFCCExtractor(config), AudioLoader()
    _write_json(output / "config.json", asdict(config))
    started = time.perf_counter()
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    project_root = Path(__file__).resolve().parents[1]
    sources = [Path(__file__).resolve(), *sorted((project_root / "src/mirfusion/representations/mfcc").glob("*.py"))]
    source_hashes = {str(path): _sha256(path) for path in sources}
    for source in sources:
        target = output / "source-snapshot" / source.relative_to(project_root)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    records = []
    with (output / "tracks.jsonl").open("w", encoding="utf-8") as stream:
        for index, track in enumerate(tracks, 1):
            record: dict[str, Any] = {"track_id": track.track_id, "work_id": track.work_id}
            try:
                audio = loader.load(track)
                artifact = extractor.extract(audio)
                signal = audio.samples[:, 0].astype(np.float64)
                checks = {"librosa_end_to_end": comparison(artifact.values, librosa_reference(signal, audio.sample_rate, config))}
                checks.update(other_reference_checks(signal, audio.sample_rate))
                key = hashlib.sha256(track.track_id.encode()).hexdigest()
                feature_path = output / "features" / f"{key}.npz"
                np.savez_compressed(
                    feature_path, values=artifact.values,
                    track_id=np.array(artifact.track_id),
                    representation_name=np.array(artifact.representation_name),
                    representation_version=np.array(artifact.representation_version),
                    audio_checksum=np.array(artifact.audio_checksum),
                    extractor_config_hash=np.array(artifact.extractor_config_hash),
                    metadata=np.array(json.dumps(artifact.metadata, allow_nan=False)),
                )
                record.update({
                    "passed": all(check["passed"] for check in checks.values()),
                    "audio_checksum": audio.checksum, "sample_rate": audio.sample_rate,
                    "duration_seconds": audio.duration_seconds, "checks": checks,
                    "feature_path": feature_path.relative_to(output).as_posix(),
                    "feature_sha256": _sha256(feature_path),
                })
            except Exception as error:
                record.update({"passed": False, "error": f"{type(error).__name__}: {error}"})
            records.append(record)
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            if index % 10 == 0 or not record["passed"]:
                print(f"validated={index}/{len(tracks)} failures={sum(not item['passed'] for item in records)} elapsed_seconds={time.perf_counter()-started:.1f}", flush=True)

    summary = {}
    for name in ("librosa_end_to_end", "python_speech_features_shared_core", "speechpy_dct", "speechpy_framing_window_power"):
        checks = [record["checks"][name] for record in records if "checks" in record]
        measured = [check for check in checks if "maximum_absolute_error" in check]
        summary[name] = {
            "tracks_checked": len(checks), "tracks_passed": sum(check["passed"] for check in checks),
            "values_compared": sum(check.get("values_compared", 0) for check in checks),
            "maximum_absolute_error": max((check["maximum_absolute_error"] for check in measured), default=None),
            "maximum_tolerance_ratio": max((check["maximum_tolerance_ratio"] for check in measured), default=None),
            "maximum_relative_error_global": max((check["relative_max_error_global"] for check in measured if check["relative_max_error_global"] is not None), default=None),
        }
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(dataset_root.resolve()), "dataset_manifest": "dataset-manifest.json",
        "dataset": "covers80", "expected_tracks": 160, "expected_works": 80,
        "tracks_processed": len(records), "tracks_passed": sum(record["passed"] for record in records),
        "all_passed": all(record["passed"] for record in records),
        "elapsed_seconds": time.perf_counter() - started,
        "python_version": platform.python_version(),
        "packages": {package: version(package) for package in (*required, "numpy", "scipy", "soundfile")},
        "git_commit": git.stdout.strip() if git.returncode == 0 else None,
        "source_sha256": source_hashes,
        "extractor_version": extractor.version, "config": asdict(config),
        "tolerances": {"rtol": 1e-10, "atol": 1e-9}, "checks": summary,
        "scope": {
            "librosa_end_to_end": "Production MFCC, same full configuration and float64 Mel basis.",
            "python_speech_features_shared_core": "Project framing, Hann, power and DCT with reference quantized bank and natural log; complete shared frames only. Does not certify default Slaney bank as PSF-equivalent.",
            "speechpy_dct": "Project DCT over reference filterbank energies, without C0 substitution. Does not certify the entire production extractor as SpeechPy-equivalent.",
            "speechpy_framing_window_power": "Project noncentered Hann STFT power against reference complete frames, correcting documented 1/N power scaling.",
            "retrieval": "No ranking or cover-identification metrics are evaluated.",
        },
    }
    _write_json(output / "report.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data/covers80/covers32k"))
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    result = run(arguments.dataset_root, arguments.output)
    print(json.dumps(result["checks"], indent=2), flush=True)
    raise SystemExit(0 if result["all_passed"] else 1)
