"""Color utilities used by the dimension renderers."""
from __future__ import annotations


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*[max(0, min(255, int(c))) for c in rgb])


def lerp(a_hex: str, b_hex: str, t: float) -> str:
    """Linear interpolate between two hex colors. t ∈ [0, 1]."""
    t = max(0.0, min(1.0, t))
    a = _hex_to_rgb(a_hex)
    b = _hex_to_rgb(b_hex)
    return _rgb_to_hex((a[0] + (b[0] - a[0]) * t,
                        a[1] + (b[1] - a[1]) * t,
                        a[2] + (b[2] - a[2]) * t))


def darken(hex_color: str, factor: float = 0.1) -> str:
    """Move color toward black by factor (0..1)."""
    r, g, b = _hex_to_rgb(hex_color)
    return _rgb_to_hex((r * (1 - factor), g * (1 - factor), b * (1 - factor)))
