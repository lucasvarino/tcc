"""Diagnóstico de componentes; não seleciona parâmetros nem reavalia retrieval.

Requer as fontes públicas previamente inspecionadas em --reference. O oráculo
Python posterior do autor usa a mesma recorrência/borda do C++ original de 2015.
As evidências sintéticas demonstram não equivalência, não medem ganho no Covers80.
"""

import argparse
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from mirfusion.matching.local_alignment import constrained_smith_waterman, mutual_neighbors


def exact_neighbors(distances, fraction):
    """Sort estável e round positivo do MATLAB; exatamente K, inclusive empates."""
    result = []
    for matrix in (distances, distances.T):
        count = int(np.floor(fraction * matrix.shape[1] + 0.5))
        selected = np.zeros(matrix.shape, dtype=bool)
        order = np.argsort(matrix, axis=1, kind="stable")[:, :count]
        np.put_along_axis(selected, order, True, axis=1)
        result.append(selected)
    return result[0] & result[1].T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.reference / "SequenceAlignment.py"
    spec = importlib.util.spec_from_file_location("author_alignment_reference", source)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    cases = [np.array(bits, dtype=bool).reshape(3, 3)
             for bits in itertools.product((False, True), repeat=9)]
    rng = np.random.default_rng(20261104)
    cases.extend(rng.random((9, 11)) < 0.2 for _ in range(100))
    mismatches = sum(abs(constrained_smith_waterman(case)
                         - reference.swalignimpconstrained(case)[0]) > 1e-10
                     for case in cases)
    # Sem resize, as duas construções já induzem rankings diferentes entre SSMs.
    # Assim não se confunde efeito de elevar distâncias ao quadrado com resize.
    images = []
    for _ in range(40):
        cloud = rng.normal(size=(18, 5))
        cloud -= cloud.mean(axis=0)
        cloud /= np.linalg.norm(cloud, axis=1, keepdims=True)
        images.append(cdist(cloud, cloud))
    euclidean = cdist(np.array(images).reshape(40, -1), np.array(images).reshape(40, -1))
    squared = cdist(np.square(images).reshape(40, -1), np.square(images).reshape(40, -1))
    np.fill_diagonal(euclidean, np.inf)
    np.fill_diagonal(squared, np.inf)
    differing = np.flatnonzero(euclidean.argmin(axis=1) != squared.argmin(axis=1))
    assert len(differing), "Fixture deve demonstrar mudança de ordenamento."
    tied = np.ones((10, 10))
    diagonal = np.eye(5, dtype=bool)
    result = {
        "scope": "component non-equivalence only; no new retrieval measurement",
        "seed": 20261104,
        "alignment_reference": {
            "url": "https://github.com/ctralie/GeometricCoverSongs/blob/c07187cd416cd97fffba7d5d3eb5091de6dff143/SequenceAlignment/SequenceAlignment.py",
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "relationship": "later author oracle; start-at-3 also verified in original 2015 C++",
            "cases": len(cases), "different_scores": int(mismatches),
            "identity_5_current": constrained_smith_waterman(diagonal),
            "identity_5_author": float(reference.swalignimpconstrained(diagonal)[0]),
        },
        "neighbor_ties_10_by_10_kappa_01": {
            "current_mutual_matches": int(mutual_neighbors(tied, 0.1).sum()),
            "original_exact_k_mutual_matches": int(exact_neighbors(tied, 0.1).sum()),
            "note": "adversarial fixture, not measured tie prevalence in real CSMs",
        },
        "ssm_euclidean_vs_squared": {
            "clouds": 40, "different_nearest_neighbors": len(differing),
            "witness_cloud": int(differing[0]),
            "euclidean_nearest": int(euclidean[differing[0]].argmin()),
            "squared_nearest": int(squared[differing[0]].argmin()),
            "note": "squaring entries before comparing images can change neighbor order",
        },
        "baseline": json.loads(Path("results/mfcc-ssm-tralie2015-2026-11-04-resume/independent_validation.json").read_text()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
