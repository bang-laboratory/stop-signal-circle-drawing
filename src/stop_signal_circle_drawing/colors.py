#!/usr/bin/env python3
from colorsys import hls_to_rgb, rgb_to_hls
from typing import Generator

import numpy as np
from scipy.interpolate import CubicSpline

hex_chars = "0123456789abcdef"


def hex_to_psychopy_rgb(hex_color: str) -> tuple[float, float, float]:
    return rgb_to_psychopy_rgb(*hex_to_rgb(hex_color))


def hex_to_hls(hex_color: str) -> tuple[float, float, float]:
    return rgb_to_hls(*hex_to_rgb(hex_color))


def rgb_to_psychopy_rgb(r: float, g: float, b: float) -> tuple[float, float, float]:
    # psychopy uses r,g,b in a -1 to +1 space
    # transform [0,1] to [-1,1]
    return (r * 2 - 1, g * 2 - 1, b * 2 - 1)


def hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    # Normalize input
    hex_color = hex_color.lstrip("#").lower()
    if len(hex_color) == 3:  # expand shorthand RGB (e.g., "f0a")
        hex_color = "".join(2 * c for c in hex_color)
    if len(hex_color) != 6:
        raise ValueError(f"hex_color must be in format RRGGBB or RGB: {hex_color}")

    assert all(char in hex_chars for char in hex_color), (
        f"All characters must be in the hexadecimal range: {hex_color}"
    )

    # interpret each 2 characters as a base-16 hex integer
    # then rescale from [0,255] to [0,1]
    r = int(hex_color[0:2], 16) / 255
    g = int(hex_color[2:4], 16) / 255
    b = int(hex_color[4:6], 16) / 255

    return (r, g, b)


def interpolate_color(start_hex: str, end_hex: str, num_steps: int) -> Generator:
    start_hsl = hex_to_hls(start_hex)
    end_hsl = hex_to_hls(end_hex)
    end_hsl = (
        start_hsl[0],
        end_hsl[1],
        end_hsl[2],
    )  # maintain hue throughout interpolation

    # print(f"{start_hsl=}")
    # print(f"{end_hsl=}")

    # for l, s in zip(
    #     np.interp(list(range(num_steps)), [0, num_steps], [start_hsl[1], end_hsl[1]]),
    #     np.interp(list(range(num_steps)), [0, num_steps], [start_hsl[2], end_hsl[2]]),
    # ):
    for l, s in zip(
        CubicSpline(
            [0, num_steps], [start_hsl[1], end_hsl[1]], bc_type=((1, 0), (1, 0))
        )(
            list(range(num_steps)),
        ),
        CubicSpline(
            [0, num_steps], [start_hsl[2], end_hsl[2]], bc_type=((1, 0), (1, 0))
        )(
            list(range(num_steps)),
        ),
    ):
        rgb_out = hls_to_rgb(start_hsl[0], l, s)
        # print((start_hsl[0], l, s), rgb_out, list(255 * x for x in rgb_out))
        yield rgb_to_psychopy_rgb(*rgb_out)
