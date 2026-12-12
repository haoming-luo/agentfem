"""A raster direction check, not an Abaqus result reader or a metrology input.

Use the pinned official Fig. 6 and a released right-edge CSV. No scale or
rotation is fitted to our contour, and no image data are redistributed.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def compare(image, data):
    from PIL import Image

    if (
        hashlib.sha256(image.read_bytes()).hexdigest()
        != "f2802cdf410f9c7404673e6940493847e24469ffccc7864ed3300900fa3c5127"
    ):
        raise ValueError("Pixel windows apply to the published 344 x 146 Fig. 6 only.")
    with Image.open(image) as im:
        gray = np.asarray(im.convert("L"), dtype=float)
    # Isolate the straight, right outer flange below the dotted initial surface.
    cols = np.arange(245, 339)
    dark = 255.0 - gray[4:42, cols]
    row = 4 + np.arange(len(dark)) @ dark / dark.sum(axis=0)
    angle = float(np.degrees(np.arctan(np.polyfit(cols, -row, 1)[0])))
    # Read horizontal change, not a point-to-point overlay: axis origin and
    # scale cancel. Gray dotted line near the held wall is not the released
    # solid curve; take the darkest pixel in its narrow right-hand corridor.
    y = np.array([80, 55, 29])
    x = 207 + np.argmin(gray[y, 207:230], axis=1)
    rise = 102.0 - y.astype(float)
    a = np.sort(data[np.isclose(data["reference_y"], 0., rtol=0., atol=1e-8)], order="reference_x")
    if len(a) < 3:
        raise ValueError("The profile has no usable edge at reference y=0 mm.")
    top = np.median(a["z"][a["reference_x"] >= 130])
    axis = a["z"][0] + (top - a["z"][0]) * rise / 102
    wall = a[(a["reference_x"] <= 90)]
    xp = np.interp(axis, wall["z"], wall["x"])
    # Compare local wall directions rather than two tip angles. Heights
    # are fractions of the straight-channel rise; crown row 4 and centre
    # row 102 are read from the pinned picture. No fitted rotation/scale.
    # In the FE contour the flange can slope *up*, so the highest tip
    # is not a valid wall height: use the physical punch stroke (70 mm).
    local = []
    for lower, upper in [(80, 60), (60, 40), (40, 20)]:
        ys = np.arange(upper, lower + 1)
        # The dotted, loaded wall is further left. At low heights the
        # two contours overlap; a one-pixel direction bound is included.
        xs = 207 + np.argmin(gray[ys, 207:226], axis=1)
        fraction = (102.0 - ys) / 98.0
        xfe = np.interp(a["z"][0] + 70.0 * fraction, wall["z"], wall["x"])
        diagram = np.polyfit(-ys, xs, 1)[0]
        estimated = np.polyfit(70.0 * fraction, xfe, 1)[0]
        local.append(
            dict(
                image_row_pair=[lower, upper],
                reference_tilt_outward_from_vertical_deg=float(
                    np.degrees(np.arctan(diagram))
                ),
                computed_tilt_outward_from_vertical_deg=float(
                    np.degrees(np.arctan(estimated))
                ),
            )
        )
    return {
        "reference_flange_deg_from_pixels": angle,
        "reference_dx_over_dz": float((x[-1] - x[0]) / (rise[-1] - rise[0])),
        "computed_dx_over_dz": float((xp[-1] - xp[0]) / (axis[-1] - axis[0])),
        "two_endpoint_one_pixel_slope_bound": float(2.0 / (rise[-1] - rise[0])),
        "wall_direction_diagnostic": local,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("figure", type=Path)
    p.add_argument("csv", type=Path)
    a = p.parse_args()
    print(
        json.dumps(
            compare(a.figure, np.genfromtxt(a.csv, delimiter=",", names=True)), indent=2
        )
    )
