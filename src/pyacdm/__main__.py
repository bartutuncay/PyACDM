"""Command line entry point.

python -m pyacdm gui                         # graphical interface (default)
python -m pyacdm batch REF FILE [FILE ...]   # process files, write results
python -m pyacdm watch REF [FOLDER]          # headless real-time mode
python -m pyacdm simulate SRC DST            # copy VIC files into DST like a running test
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from .settings import Settings
from .vic import natural_key


def _settings(args) -> Settings:
    s = Settings.load(args.settings) if getattr(args, "settings", None) else Settings()
    if getattr(args, "subset", None):
        s.dic.subset = args.subset
    return s


def cmd_batch(args) -> None:
    from .processing import Processor, ResultWriter

    s = _settings(args)
    proc = Processor(args.reference, s)
    files = sorted(
        {Path(f) for f in args.files} - {Path(args.reference)}, key=lambda p: natural_key(p.name)
    )
    out = Path(args.output) if args.output else Path(args.reference).parent / "acdm_results"
    writer = ResultWriter(out, s, enabled=not args.no_save)
    for f in files:
        try:
            r = proc.process(f)
        except Exception as exc:  # noqa: BLE001
            print(f"{f.name}: skipped ({exc})")
            writer.skipped(f.name, "error")
            continue
        writer.submit(r)
        print(
            f"{f.name}: {len(r.branches):3d} branches, {r.n_points:4d} points, "
            f"w_max={r.max_width:.4f} mm, area={r.crack_area_pct:.3f} %, "
            f"{1000 * r.timings['total']:.0f} ms"
        )
    writer.close()
    print("Results not saved (--no-save)" if args.no_save else f"Results in {out}")


def cmd_watch(args) -> None:
    from .processing import Processor
    from .realtime import RealTimeRunner
    from .vic import LoadTable

    s = _settings(args)
    if args.process_all:
        s.realtime.process_all = True
    if args.delay is not None:
        s.realtime.delay = args.delay
    if args.no_save:
        s.realtime.save_results = False
    proc = Processor(args.reference, s)
    folder = Path(args.folder) if args.folder else Path(args.reference).parent
    table = LoadTable(args.loads, channel=args.channel) if args.loads else None

    def show(r):
        print(
            f"{r.name}: w_max={r.max_width:.4f} mm  area={r.crack_area_pct:.3f} %  "
            f"load={r.load}  {1000 * r.timings['total']:.0f} ms",
            flush=True,
        )

    runner = RealTimeRunner(
        proc, folder, args.output, on_result=show, load_table=table, include_existing=args.existing
    )
    try:
        runner.run()
    except KeyboardInterrupt:
        runner.stop()


def cmd_simulate(args) -> None:
    """Write files chunk by chunk (like a slow writer) to exercise the watcher."""
    src, dst = Path(args.source), Path(args.destination)
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob(args.pattern), key=lambda p: natural_key(p.name))
    for f in files:
        data = f.read_bytes()
        target = dst / f.name
        with open(target, "wb") as fh:
            chunk = max(1, len(data) // 5)
            for i in range(0, len(data), chunk):
                fh.write(data[i : i + chunk])
                fh.flush()
                time.sleep(args.write_time / 5)
        print(f"Copied {f.name}", flush=True)
        time.sleep(args.interval)


def cmd_gui(args) -> None:
    from .gui import run

    run(args.settings)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        prog="pyacdm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd")

    g = sub.add_parser("gui", help="start the graphical interface")
    g.add_argument("--settings", help="settings.json to start with")
    g.set_defaults(func=cmd_gui)

    b = sub.add_parser("batch", help="process a list of files")
    b.add_argument("reference", help="reference VIC .mat file (undeformed stage)")
    b.add_argument("files", nargs="+")
    b.add_argument("-o", "--output")
    b.add_argument("--subset", type=int, help="DIC subset size [px]")
    b.add_argument("--settings")
    b.add_argument("--no-save", action="store_true", help="do not write result files")
    b.set_defaults(func=cmd_batch)

    w = sub.add_parser("watch", help="headless real-time processing")
    w.add_argument("reference")
    w.add_argument("folder", nargs="?", help="folder to watch (default: folder of the reference)")
    w.add_argument("-o", "--output")
    w.add_argument("--subset", type=int)
    w.add_argument("--settings")
    w.add_argument("--loads", help="VIC-Snap analog data CSV")
    w.add_argument("--channel", help="column of the CSV to use as load")
    w.add_argument("--existing", action="store_true", help="also process files already present")
    w.add_argument("--process-all", action="store_true", help="never skip queued files")
    w.add_argument("--delay", type=float, help="seconds to wait after a file is complete")
    w.add_argument("--no-save", action="store_true", help="do not write result files")
    w.set_defaults(func=cmd_watch)

    m = sub.add_parser("simulate", help="copy files one by one into a folder")
    m.add_argument("source")
    m.add_argument("destination")
    m.add_argument("--interval", type=float, default=5.0)
    m.add_argument("--write-time", type=float, default=1.0, help="seconds spent writing each file")
    m.add_argument("--pattern", default="*.mat")
    m.set_defaults(func=cmd_simulate)

    args = ap.parse_args(argv)
    if args.cmd is None:
        args = ap.parse_args(["gui"] + (argv or sys.argv[1:]))
    args.func(args)


if __name__ == "__main__":
    main()
