"""Command line entry point: `python -m fraudshield.cli <command>`."""

import argparse
import sys
import urllib.error

from .config import get_settings


def main(argv: list[str] | None = None) -> int:
    """Dispatch a sub-command."""
    p = argparse.ArgumentParser(prog="fraudshield", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="simulate data, train the platform model, build the database")
    b = sub.add_parser("benchmark", help="train and evaluate on a public dataset")
    b.add_argument("dataset", choices=["ulb", "paysim"])
    d = sub.add_parser("download", help="download a public dataset")
    d.add_argument("dataset", choices=["ulb", "paysim"])
    sub.add_parser("report", help="regenerate docs/EVALUATION_REPORT.md from reports/*.json")
    s = sub.add_parser("serve", help="run the API and dashboard")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    a = p.parse_args(argv)
    cfg = get_settings()

    if a.cmd == "serve":
        import uvicorn
        uvicorn.run("fraudshield.api.main:app", host=a.host, port=a.port)
        return 0
    from . import pipeline
    from .data import public
    try:
        if a.cmd == "build":
            pipeline.build_platform(cfg)
        elif a.cmd == "benchmark":
            pipeline.benchmark(cfg, a.dataset)
        elif a.cmd == "download":
            print(getattr(public, f"download_{a.dataset}")(cfg.data_dir))
        else:
            from .models.report import write_report
            print(write_report(cfg))
    except urllib.error.URLError as e:
        print(f"Download failed: {e}. See docs/DATASETS.md for manual instructions.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
