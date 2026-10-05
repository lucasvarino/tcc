"""Decodificação local sem reamostragem ou normalização de amplitude."""

import hashlib

import soundfile as sf

from mirfusion.domain.models import AudioArtifact, Track


class AudioLoader:
    def load(self, track: Track) -> AudioArtifact:
        """Lê WAV/FLAC/MP3 conforme suporte do libsndfile instalado.

        Hash e decodificação usam o mesmo arquivo aberto. Canais e taxa
        originais são preservados, inclusive para arquivos mono.
        """
        path = track.path.resolve()
        with path.open("rb") as file:
            checksum = hashlib.file_digest(file, "sha256").hexdigest()
            file.seek(0)
            samples, sample_rate = sf.read(file, dtype="float32", always_2d=True)
        return AudioArtifact(
            track_id=track.track_id,
            samples=samples,
            sample_rate=int(sample_rate),
            source_path=path,
            checksum=checksum,
        )
