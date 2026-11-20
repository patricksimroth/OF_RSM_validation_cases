#!/bin/bash
# run_postpro.sh - redraw a study's figures from its archived raw data, using
# the PERMANENT scripts in <case>/_postProcessing (not the copies in run/).
#
#   ./run_postpro.sh results/turbulentFlatPlate/SALSA
#   ./run_postpro.sh results/turbulentFlatPlate/SALSA cf_validation profile_validation
#   ./run_postpro.sh --plot results/turbulentFlatPlate/SALSA       figures from the caches only
#   ./run_postpro.sh --extract results/turbulentFlatPlate/SALSA    fill the caches only
#
# No solver, no meshing: every script reads <study>/_rundata/ (written by
# run_study.sh) through PP_RUN_CASE_DIR and writes back into <study>/.  Same
# order as the drivers - postpro first, the rest alphabetically, dashboard
# last - and `_`-prefixed helpers are never executed.  Any folder under
# results/<case>/ that holds a _rundata/ works (also supporting_studies/*).
# --plot / --extract set PP_STAGE: plot starts no pvbatch and no OpenFOAM and
# uses out-of-date caches as they are; extract only fills the per-run caches
# and renders the field images.  Default: both.
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PYTHON="${SCRIPT_DIR}/../.venv/bin/python3"

STAGE=all
ARGS=()
for arg in "$@"; do
    case "${arg}" in
        --plot)    STAGE=plot ;;
        --extract) STAGE=extract ;;
        -*)        echo "[error] unknown option: ${arg}"; exit 2 ;;
        *)         ARGS+=("${arg}") ;;
    esac
done
set -- "${ARGS[@]+"${ARGS[@]}"}"

if [ $# -lt 1 ]; then
    sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi

STUDY_DIR="$(cd "$1" 2>/dev/null && pwd)" || { echo "[error] no such directory: $1"; exit 2; }
shift
RUNDATA="${STUDY_DIR}/_rundata"
STUDY="$(basename "${STUDY_DIR}")"

# The scripts write into the parent of PP_RUN_CASE_DIR, but take the case name
# and the reference data from this repo's <case>/_postProcessing, so the folder
# must lie under results/<case>/ of THIS repo.
case "${STUDY_DIR}/" in
    "${SCRIPT_DIR}/results/"*/*/) ;;
    *) echo "[error] ${STUDY_DIR}"
       echo "        is not a folder under ${SCRIPT_DIR}/results/<case>/"
       exit 2 ;;
esac
RELATIVE="${STUDY_DIR#"${SCRIPT_DIR}/results/"}"
CASE="${RELATIVE%%/*}"
PP_SRC="${SCRIPT_DIR}/${CASE}/_postProcessing"

[ -d "${RUNDATA}" ] || { echo "[error] ${RUNDATA} missing - was this folder written by run_study.sh?"; exit 2; }
[ -d "${PP_SRC}" ]  || { echo "[error] no post-processing scripts at ${PP_SRC}"; exit 2; }
[ -x "${VENV_PYTHON}" ] || { echo "[error] venv python not found: ${VENV_PYTHON}"; exit 2; }
MANIFEST_STUDY="$("${VENV_PYTHON}" -c "import json,sys; print(json.load(open(sys.argv[1]))['study'])" \
                  "${RUNDATA}/study_manifest.json" 2>/dev/null)"
if [ "${MANIFEST_STUDY}" != "${STUDY}" ]; then
    echo "[note] archived manifest names study '${MANIFEST_STUDY}' (folder renamed); redrawing into '${STUDY}'"
fi

# Script order: explicit subset if given, else everything the drivers would run.
if [ $# -gt 0 ]; then
    NAMES=()
    for s in "$@"; do NAMES+=("${s%.py}.py"); done
else
    mapfile -t ALL < <(cd "${PP_SRC}" && ls -1 *.py | grep -v '^_' | sort)
    NAMES=()
    for n in "${ALL[@]}"; do [ "$n" = "postpro.py" ] && NAMES+=("$n"); done
    for n in "${ALL[@]}"; do [ "$n" != "postpro.py" ] && [ "$n" != "dashboard.py" ] && NAMES+=("$n"); done
    for n in "${ALL[@]}"; do [ "$n" = "dashboard.py" ] && NAMES+=("$n"); done
fi

echo "=========================================="
echo "study   : ${CASE}/${RELATIVE#"${CASE}/"}  (redraw from archive, no solve)"
echo "stage   : ${STAGE}"
echo "scripts : ${PP_SRC}"
echo "data    : ${RUNDATA}"
echo "=========================================="

export PP_RUN_CASE_DIR="${RUNDATA}" PP_STAGE="${STAGE}"
FAILED=()
for name in "${NAMES[@]}"; do
    if [ ! -f "${PP_SRC}/${name}" ]; then
        echo "  [FAILED] ${name}: not in ${PP_SRC}"
        FAILED+=("${name}"); continue
    fi
    log="${RUNDATA}/${name%.py}.log"
    printf "  -> %-24s" "${name}"
    if (cd "${PP_SRC}" && "${VENV_PYTHON}" "${name}") > "${log}" 2>&1; then
        echo "ok"
    else
        echo "FAILED (log: ${log})"
        FAILED+=("${name}")
    fi
done

# provenance.json records the code that produced the DATA.  Redrawn figures
# come from whatever post-processing code is checked out NOW, so record that
# too - otherwise the folder would claim one commit while its figures were
# drawn by another.  Kept PER SCRIPT and merged across calls, because a
# partial redraw (`run_postpro.sh <study> cf_validation`) refreshes only that
# script's figures and must not erase the record of the others.
(
    cd "${SCRIPT_DIR}"
    commit="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
    dirty=false; [ -n "$(git status --porcelain -- "${CASE}/_postProcessing" 2>/dev/null)" ] && dirty=true
    "${VENV_PYTHON}" - "${STUDY_DIR}/postpro_rerun.json" "${commit}" "${dirty}" \
        "${NAMES[*]}" "${FAILED[*]:-}" "${STAGE}" <<'PY'
import json, os, sys
from datetime import datetime
out, commit, dirty, ran, failed, stage = sys.argv[1:7]
failed = set(failed.split())
record = {}
if os.path.isfile(out):
    try:
        record = json.load(open(out))
    except ValueError:
        record = {}
if not isinstance(record.get("scripts"), dict):
    record["scripts"] = {}
record["note"] = ("figures redrawn from _rundata by run_postpro.sh, one entry "
                  "per script ('stage' of the call that drew them; 'extracted*' = "
                  "last --extract call, caches and field images only); the data "
                  "itself is described by provenance.json")
now = datetime.now().astimezone().isoformat(timespec="seconds")
for name in ran.split():
    entry = record["scripts"].setdefault(name, {})
    if stage == "extract":
        entry.update({"extracted": now, "extracted_commit": commit,
                      "extracted_dirty": dirty == "true", "extracted_ok": name not in failed})
    else:
        entry.update({"written": now, "postprocessing_commit": commit,
                      "postprocessing_dirty": dirty == "true",
                      "ok": name not in failed, "stage": stage})
json.dump(record, open(out, "w"), indent=2)
PY
)

echo "=========================================="
if [ ${#FAILED[@]} -eq 0 ]; then
    echo "Redraw of '${STUDY}' completed successfully -> ${STUDY_DIR}"
    exit 0
fi
echo "Redraw of '${STUDY}' completed with failures: ${FAILED[*]}"
exit 1
