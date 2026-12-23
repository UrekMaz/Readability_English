"""Command line entry point: ``uv run python -m dashboard [command]``."""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path


def serve(args) -> None:
    from .web.app import app
    print(f"Levelling interface: http://{args.host}:{args.port}  (first load takes about a minute)", flush=True)
    if args.debug:
        app.run(host=args.host, port=args.port, debug=True)
    else:
        from waitress import serve as waitress_serve
        waitress_serve(app, host=args.host, port=args.port, threads=8)


def download(_args) -> None:
    """Fetch every model once, then run each stage so problems show up here."""
    import nltk
    for package in ("wordnet", "omw-1.4", "gutenberg", "cmudict", "punkt", "punkt_tab",
                    "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng"):
        if not nltk.download(package, quiet=True):
            sys.exit(f"Could not download NLTK package {package!r}. Check your connection and rerun.")
    from .api import PANELS, features, render
    text = "Tara walked through the quiet garden. Her grandmother smiled at the small mango tree."
    result = features(text)
    for dimension in PANELS:
        render(text, dimension)
    if result["warnings"]:
        sys.exit("Setup incomplete:\n  " + "\n  ".join(result["warnings"]))
    print("Setup complete. Start the interface with: uv run python -m dashboard")


def _text(args) -> str:
    return Path(args.file).read_text(encoding="utf-8") if args.file else args.text


def run(args) -> None:
    from . import api
    # Libraries print progress to stdout; keep it out of the JSON.
    with contextlib.redirect_stdout(sys.stderr):
        out = _result(api, args)
    if args.out:
        Path(args.out).write_text(out, encoding="utf-8")
        print(f"Wrote {args.out}", file=sys.stderr)
    else:
        sys.stdout.buffer.write(out.encode("utf-8") + b"\n")


def _result(api, args) -> str:
    if args.command == "render":
        body = "\n".join(api.render(_text(args), d) for d in (args.dimension or api.PANELS))
        return f"<!doctype html><meta charset='utf-8'><body style='font-family:sans-serif;padding:24px'>{body}</body>"
    return json.dumps(getattr(api, args.command)(_text(args), args.grade), indent=2, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m dashboard", description=__doc__)
    commands = parser.add_subparsers(dest="command")
    p = commands.add_parser("serve", help="start the web interface (default)")
    p.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", 5050)))
    p.add_argument("--debug", action="store_true", help="auto-reload; local development only")
    p.set_defaults(func=serve)
    p = commands.add_parser("download", help="fetch all models and check the setup")
    p.set_defaults(func=download)
    for name, text in (("features", "grade and radar scores as JSON"),
                       ("analyze", "full word-level analysis as JSON"),
                       ("render", "annotated panels as HTML")):
        p = commands.add_parser(name, help=text)
        source = p.add_mutually_exclusive_group(required=True)
        source.add_argument("--text")
        source.add_argument("--file", help="UTF-8 text file")
        p.add_argument("--grade", type=int, choices=range(2, 9), default=5, help="target grade (default 5)")
        p.add_argument("--out", help="write here instead of the terminal")
        if name == "render":
            p.add_argument("--dimension", action="append", choices=["D1", "D2", "D3", "D4", "D7"])
        p.set_defaults(func=run)
    args = parser.parse_args(sys.argv[1:] or ["serve"])
    args.func(args)


if __name__ == "__main__":
    main()
