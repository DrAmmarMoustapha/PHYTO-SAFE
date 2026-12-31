"""Public checks, plots and optional local reanalysis for PHYTO-SAFE."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
PANELS = ("T21", "ATG", "Plant", "SID")
INPUTS = [f"{panel}.npz" for panel in PANELS] + ["bridge.csv"]


def run_step(workspace, name, *args):
    print("Running", name, *args, flush=True)
    subprocess.run([sys.executable, str(ROOT / "src" / f"{name}.py"), *args],
                   cwd=workspace, check=True)


def verify():
    """Verify the public snapshot and check cross-file identities."""
    manifest = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for entry in manifest:
        digest, filename = entry.split("  ", 1)
        if hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Checksum mismatch in {filename}")
    print(f"Verified {len(manifest)} public reference files.", flush=True)
    subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                   cwd=ROOT, check=True)


def reconstruct(workspace, data):
    shutil.copyfile(ROOT / "audit/sources.json", workspace / "audit/sources.json")
    if data:
        for record in json.loads((ROOT / "audit/sources.json").read_text()):
            path = data / record["file"]
            if not path.is_file():
                raise SystemExit(f"Missing local snapshot {path}")
            shutil.copyfile(path, workspace / "data" / path.name)
    for step in ("fetch", "prepare", "link", "sider"):
        run_step(workspace, step)
    for args in [("T21",), ("ATG",), ("T21", "plant"), ("SID",)]:
        run_step(workspace, "train", *args)
        run_step(workspace, "evaluate", *args)
    for step in ("inputs", "bridge"):
        run_step(workspace, step)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--figures", action="store_true", help="Draw figures from public summaries")
    mode.add_argument("--replay", type=Path, metavar="CACHE", help="Use a local directory of five authorised input files")
    mode.add_argument("--full", action="store_true", help="Rebuild from source datasets and refit the models")
    parser.add_argument("--data", type=Path, help="Local snapshots for --full, otherwise download from providers")
    parser.add_argument("--compare", action="store_true", help="Require byte-identical aggregate CSVs after analysis")
    args = parser.parse_args()
    if args.data and not args.full:
        parser.error("--data requires --full")
    if args.compare and not (args.replay or args.full):
        parser.error("--compare requires --replay or --full")
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        parser.error("Use normal Python mode to keep scientific assertions enabled")
    if not (args.figures or args.replay or args.full):
        verify()
        return
    base = ROOT / "runs"
    base.mkdir(exist_ok=True)
    workspace = Path(tempfile.mkdtemp(prefix="local-", dir=base))
    print("Local output directory", workspace, flush=True)
    for name in ("results", "figures", "data", "cache", "work", "audit"):
        (workspace / name).mkdir()
    if args.figures:
        for src in (ROOT / "results").glob("*.csv"):
            shutil.copyfile(src, workspace / "results" / src.name)
    else:
        if args.replay:
            for filename in INPUTS:
                src = args.replay / filename
                if not src.is_file():
                    parser.error(f"Missing replay input {src}")
                shutil.copyfile(src, workspace / "cache" / src.name)
        else:
            reconstruct(workspace, args.data)
        for panel in PANELS:
            run_step(workspace, "stats2", panel)
        for step in ("clinical", "workload", "validate", "audit_cases"):
            run_step(workspace, step)
    for name in ("plot2", "plot_pairs"):
        run_step(workspace, name)
    if args.compare:
        refs = sorted((ROOT / "results").glob("*.csv"))
        differ = [p.name for p in refs if p.read_bytes() != (workspace / "results" / p.name).read_bytes()]
        if differ:
            raise SystemExit("Different CSV files: " + ", ".join(differ))
        print(f"All {len(refs)} aggregate CSVs reproduced byte for byte.")


if __name__ == "__main__":
    main()
