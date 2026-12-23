"""HTML rendering helpers shared by all dimensions.

We emit small, self-contained HTML snippets (with inline styles) so they can be
embedded in a notebook via IPython.display.HTML or served from a web app
without any extra CSS bundling.
"""
from __future__ import annotations
from html import escape
from typing import Iterable


_BASE_WRAP_STYLE = (
    "font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; "
    "line-height: 2.2; font-size: 16px; padding: 16px; background:#fafafa; "
    "border:1px solid #e0e0e0; border-radius:8px; color:#222;"
)

_METRIC_CARD_STYLE = (
    "display:inline-block; min-width:140px; padding:10px 14px; margin:4px 6px 0 0; "
    "background:#fff; border:1px solid #e0e0e0; border-radius:8px; "
    "font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;"
)

_LEGEND_WRAP_STYLE = (
    "margin: 8px 0 14px 0; padding: 10px 12px; background:#fff; "
    "border:1px solid #e0e0e0; border-radius:8px; "
    "font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif; font-size:13px;"
)


_METRIC_TOOLTIP_CSS = """
<style>
.d-mcard { position: relative; }
.d-mcard[data-tip]:hover::after {
  content: attr(data-tip);
  position: absolute;
  bottom: calc(100% + 8px);
  left: 0;
  background: #1f2933;
  color: #fff;
  padding: 7px 10px;
  border-radius: 6px;
  font: 400 12px/1.45 -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
  text-transform: none;
  letter-spacing: normal;
  width: max-content;
  max-width: 300px;
  white-space: normal;
  z-index: 9999;
  box-shadow: 0 4px 12px rgba(0,0,0,0.18);
  pointer-events: none;
}
.d-mcard[data-tip]:hover::before {
  content: '';
  position: absolute;
  bottom: calc(100% + 2px);
  left: 18px;
  border: 6px solid transparent;
  border-top-color: #1f2933;
  z-index: 9999;
  pointer-events: none;
}
</style>
""".strip()


def render_metrics(metrics: dict) -> str:
    """metrics: {label -> value | (value, tooltip)}

    Each card may optionally carry a tooltip (the dictionary value can be
    either a plain scalar or a ``(value, tooltip)`` tuple).  When a tooltip
    is supplied, the entire card becomes hover-able with an instant CSS
    popup; a small "?" badge marks the card as explainable.
    """
    cards = []
    for label, raw in metrics.items():
        if isinstance(raw, tuple) and len(raw) == 2:
            value, tip = raw
        else:
            value, tip = raw, ""
        tip_attr  = f' data-tip="{escape(str(tip))}"' if tip else ""
        help_html = (' <span style="font-size:10px; color:#999; '
                     'border:1px solid #ccc; border-radius:50%; '
                     'padding:0 4px;">?</span>' if tip else "")
        cursor = " cursor:help;" if tip else ""
        cards.append(
            f'<div class="d-mcard" style="{_METRIC_CARD_STYLE}{cursor}"{tip_attr}>'
            f'<div style="font-size:11px; color:#666; text-transform:uppercase; '
            f'letter-spacing:.5px;">{escape(label)}{help_html}</div>'
            f'<div style="font-size:20px; font-weight:600; color:#222;">'
            f'{escape(str(value))}</div>'
            f"</div>"
        )
    return _METRIC_TOOLTIP_CSS + '<div style="margin:8px 0;">' + "".join(cards) + "</div>"


def render_legend(items: Iterable[tuple[str, str, str]]) -> str:
    """Each item: (swatch_inline_style, label, optional_note_or_'')."""
    pieces = []
    for swatch_style, label, note in items:
        pieces.append(
            f'<span style="display:inline-flex; align-items:center; margin-right:14px;">'
            f'<span style="display:inline-block; width:14px; height:14px; margin-right:6px; '
            f'border-radius:3px; {swatch_style}"></span>'
            f'<span><strong>{escape(label)}</strong>'
            + (f' <span style="color:#666;">— {escape(note)}</span>' if note else "")
            + "</span></span>"
        )
    return f'<div style="{_LEGEND_WRAP_STYLE}"><strong>Legend:</strong> ' + "".join(pieces) + "</div>"


def wrap_text_block(inner_html: str) -> str:
    return f'<div style="{_BASE_WRAP_STYLE}">{inner_html}</div>'


def render_page(title: str, legend_html: str, metrics_html: str, body_html: str) -> str:
    return (
        f'<div style="font-family:-apple-system,BlinkMacSystemFont,sans-serif;">'
        f'<h3 style="margin:0 0 6px 0;">{escape(title)}</h3>'
        f"{metrics_html}"
        f"{legend_html}"
        f"{wrap_text_block(body_html)}"
        f"</div>"
    )
