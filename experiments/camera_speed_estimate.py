"""Mean camera speed per illumination series from the video durations.

The physical path length per video was not measured frame by frame; the
operators estimate it at 90-100 cm. This script divides each path length by the
MP4 stream duration stored in ``results/72_video_cekim_hizi.xlsx`` (sheet
"Tahmini Fiziksel Hız") and reports the mean, minimum and maximum speed for all
videos and for each illumination series (Aydınlık = daylight, Loş = dim,
Parlak ışık = flash).
"""
import argparse
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_INPUT = HERE / "results" / "72_video_cekim_hizi.xlsx"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--path-cm", type=float, nargs="+", default=[90.0, 100.0])
    args = parser.parse_args()

    videos = pd.read_excel(args.input, sheet_name="Tahmini Fiziksel Hız")
    duration = videos["Akış süresi (s)"]
    for length in args.path_cm:
        speed = length / duration
        by_light = speed.groupby(videos["Işık"]).mean().round(1).to_dict()
        print(f"{length:.0f} cm: mean {speed.mean():.1f} cm/s, range {speed.min():.1f}-{speed.max():.1f} cm/s, "
              f"by series {by_light}")


if __name__ == "__main__":
    main()
