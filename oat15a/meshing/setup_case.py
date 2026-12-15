"""
setup_case.py - assemble a ready-to-run OAT15A case: base_case + model + mesh.

    ./oat15a/setup_case.sh <target> [--model SSGLRROmega2019]
        [--mesh gmshTri] [--set wallCellSize=0.0025 nPrisms=40] [--alpha 2.5] [--ranks 16]

    cd <target> && ./Allrun          (again after a time limit: continues)

--model is a folder of oat15a/ (SpalartAllmarasSALSA, SSGLRROmega2019), --mesh one of
blockMesh, gmshTri, gmshHex (airfoil_mesh.py, its `defaults` are the parameters for
--set).  <target> must not exist yet.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import shutil
import sys
import time
from pathlib import Path

from airfoil_mesh import APPROACHES, ApproachError

CASE_DIR = Path(__file__).resolve().parents[1]
MODELS = sorted(d.parent.parent.name for d in CASE_DIR.glob("*/constant/turbulenceProperties")
                if d.parent.parent.name != "base_case")


def parse_value(text):
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def set_entry(path, key, value):
    text, count = re.subn(rf"(?m)^({key}\s+)[^;]+;", rf"\g<1>{value};", path.read_text(), count=1)
    if not count:
        raise SystemExit(f"[error] no entry {key} in {path}")
    path.write_text(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", type=Path)
    parser.add_argument("--model", default="SpalartAllmarasSALSA", choices=MODELS)
    parser.add_argument("--mesh", default="blockMesh", choices=sorted(APPROACHES))
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="mesh parameters that differ from the approach's defaults")
    parser.add_argument("--alpha", type=float, help="angle of attack [deg], default 3.5")
    parser.add_argument("--ranks", type=int, help="MPI ranks, default 8")
    args = parser.parse_args(argv)

    target = args.target.resolve()
    if target.exists():
        print(f"[error] {target} exists already")
        return 2
    params = {key: parse_value(value) for key, _, value in (s.partition("=") for s in args.set)}
    approach = APPROACHES[args.mesh]
    try:
        approach.validate(params)
    except ApproachError as exc:
        print(f"[error] {exc}")
        return 2

    shutil.copytree(CASE_DIR / "base_case", target)
    shutil.copytree(CASE_DIR / args.model, target, dirs_exist_ok=True)
    if args.alpha is not None:
        set_entry(target / "constant" / "flowConditions", "alpha", f"{args.alpha:g}")
    if args.ranks is not None:
        set_entry(target / "system" / "decomposeParDict", "numberOfSubdomains", args.ranks)

    start = time.perf_counter()
    failed = None
    try:
        mesh = approach.generate(target, params)
    except ApproachError as exc:
        failed = exc
    (target / "meshLogs").mkdir()
    for log in target.glob("log.*"):
        shutil.move(str(log), str(target / "meshLogs" / log.name))
    if failed:
        print(f"[FAILED] {args.mesh}: {failed} in {target / 'meshLogs'}")
        return 1
    mesh["generate_seconds"] = round(time.perf_counter() - start, 1)
    (target / "case_info.json").write_text(json.dumps(
        {"model": args.model, "approach": args.mesh, "params": params, "mesh": mesh}, indent=2) + "\n")
    print(f"[ok] {target}: {args.model}, {args.mesh}, {mesh['nCells']} cells, non-orthogonality "
          f"max {mesh['maxNonOrtho']:.0f} deg, skewness max {mesh['maxSkewness']:.1f} "
          f"({mesh['generate_seconds']:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
