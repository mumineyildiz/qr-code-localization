"""Pass-level comparisons of AdaptLIME-QR with the 12 reference configurations.

Reads the frame records of the common five-repetition experiment
(``results/72_video_13_yontem_5_tekrar_kare_kayitlari.zip``) and writes
``results/pairwise_tests_adaptlime_vs_12.csv``.

For each comparison and for the full set and the dim series it reports
  * the discordant passes (AdaptLIME-QR only / reference only),
  * the two-sided exact McNemar p-value,
  * sign-flip permutation p-values with the paired differences summed within
    each video (72 blocks) and within each QR identity (8 blocks),
and the Holm-adjusted p-values across the 12 comparisons.

Pass outcomes are identical in all repetitions, so repetition 1 is used.
Permutation p-values are exact for up to 22 nonzero blocks and otherwise use
400,000 random sign assignments (seed 7).
"""
import argparse
import gzip
import itertools
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
DEFAULT_RECORDS = HERE / "results" / "72_video_13_yontem_5_tekrar_kare_kayitlari.zip"
DEFAULT_OUTPUT = HERE / "results" / "pairwise_tests_adaptlime_vs_12.csv"
DIM_LABEL = "Loş"


def load_pass_outcomes(path, repetition=1):
    archive = zipfile.ZipFile(path)
    methods = json.loads(archive.read("environment.json"))["methods"]
    rows = []
    prefix = f"repeat-{repetition:02d}/"
    for name in archive.namelist():
        if not (name.startswith(prefix) and name.endswith(".json.gz")):
            continue
        record = json.loads(gzip.decompress(archive.read(name)))
        for meta, frames in record["passes"]:
            qr, light, _angle, order, *_ = meta
            video = meta[5]
            decoded = [False] * len(methods)
            for frame in frames:
                for m, entry in enumerate(frame[1:]):
                    decoded[m] = decoded[m] or bool(entry[1])
            rows.append({"video": video, "order": order, "qr": qr, "light": light,
                         **{m: d for m, d in zip(methods, decoded)}})
    return pd.DataFrame(rows), methods


def sign_flip(diff, groups, exact_limit=22, draws=400_000, seed=7):
    sums = diff.groupby(groups).sum().to_numpy()
    sums = sums[sums != 0]
    if sums.size == 0:
        return 1.0, 0
    observed = abs(sums.sum())
    if sums.size <= exact_limit:
        signs = np.array(list(itertools.product((1, -1), repeat=sums.size)))
        return float((np.abs(signs @ sums) >= observed - 1e-9).mean()), int(sums.size)
    signs = np.random.default_rng(seed).choice((1, -1), size=(draws, sums.size))
    hits = (np.abs(signs @ sums) >= observed - 1e-9).sum()
    return float((hits + 1) / (draws + 1)), int(sums.size)


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (p.size - rank) * p[i]))
        adjusted[i] = running
    return adjusted


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--records", type=Path, default=DEFAULT_RECORDS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    passes, methods = load_pass_outcomes(args.records)
    target, references = methods[-1], methods[:-1]
    assert target == "AdaptLIME-QR" and len(references) == 12 and len(passes) == 360

    rows = []
    for subset, data in (("All", passes), ("Dim", passes[passes.light == DIM_LABEL])):
        for ref in references:
            diff = data[target].astype(int) - data[ref].astype(int)
            a, b = int((diff == 1).sum()), int((diff == -1).sum())
            p_mcnemar = binomtest(a, a + b).pvalue if a + b else 1.0
            p_video, n_video = sign_flip(diff, data.video)
            p_id, n_id = sign_flip(diff, data.qr)
            rows.append({"subset": subset, "reference": ref, "adaptlime_only": a, "reference_only": b,
                         "p_mcnemar": p_mcnemar, "p_signflip_video": p_video, "nonzero_videos": n_video,
                         "p_signflip_identity": p_id, "nonzero_identities": n_id})
    table = pd.DataFrame(rows)
    for subset in ("All", "Dim"):
        mask = table.subset == subset
        for column in ("p_mcnemar", "p_signflip_video", "p_signflip_identity"):
            table.loc[mask, column + "_holm"] = holm(table.loc[mask, column])
    table.to_csv(args.output, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
