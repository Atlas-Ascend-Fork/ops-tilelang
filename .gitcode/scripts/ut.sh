#!/usr/bin/env bash

# Run regular TileKernels pytest cases on one or more devices (xdist workers
# are bound round-robin to the device list by tests/conftest.py), on both
# Ascend codegen backends: "auto" (default, AscendC) then "pto" (PTO codegen).
# Override the backend list with UT_TARGETS, e.g. UT_TARGETS="auto" or
# UT_TARGETS="pto".
#
# PR CI compares the checked-out commit with its verified Git base. Local runs
# may supply a pr_filelist.txt instead. Incremental mode statically discovers
# tests affected by changed Python modules, including transitive imports.
# Shared-file changes, non-additive __init__.py changes, or uncertainty in
# production code run the complete L0 scope. Additive exports in __init__.py
# stay incremental only when import order and initialization are verified safe.
# PR CI uses the first parent of the verified CI_MERGE_SHA and falls back to
# full L0 if unavailable. Local manifests can use BASE_REF or a target merge base.
# Internal imports in module-level control flow or class scopes also require full
# L0, including in test files because collection can initialize shared state.
# Other file-local uncertainty in ordinary tests includes its downstream tests,
# falling back to full L0 when the affected tests cannot be established safely.
# No operator-to-test mapping is required. Override the changed-file list with
# PR_FILELIST and global full-test rules with FULL_TEST_TRIGGER_CONFIG.
#
# Optional overrides:
#   DEVICE_ID=1,3 PYTEST_WORKERS=6 bash scripts/ut.sh
#   bash scripts/ut.sh tests/quant/test_swiglu_forward.py -k case_name
#
# Benchmark regression mode (opt-in): TK_RUN_BENCHMARK=1 runs only the
# benchmark-marked cases (--run-benchmark) once, with 1 worker on the
# default backend, comparing against tests/benchmark_baselines/
# (comparison only; never refreshes baselines). Targets follow the same
# selection rules as functional tests (args > pr_filelist > tests/).
#   TK_RUN_BENCHMARK=1 bash scripts/ut.sh tests

set -Eeo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
CONDA_ENV="${CONDA_ENV:-tl_tilelang0922ci}"
DEVICE_ID="${DEVICE_ID:-${ASCEND_RT_VISIBLE_DEVICES:-1,2,3}}"
PYTEST_WORKERS="${PYTEST_WORKERS:-9}"
PR_FILELIST="${PR_FILELIST:-${ROOT_DIR}/pr_filelist.txt}"
FULL_TEST_TRIGGER_CONFIG="${FULL_TEST_TRIGGER_CONFIG:-${ROOT_DIR}/.gitcode/config/full_test_triggers.conf}"

if [[ ! "${PYTEST_WORKERS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "PYTEST_WORKERS must be a positive integer, got: ${PYTEST_WORKERS}" >&2
    exit 2
fi

if [[ -z "${DEVICE_ID}" || ! "${DEVICE_ID}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo "DEVICE_ID must be one or more comma-separated device ids, got: ${DEVICE_ID}" >&2
    exit 2
fi

source /root/miniconda3/etc/profile.d/conda.sh
conda activate "${CONDA_ENV}"
source /data/ops-tilelang-ci/legacy-20260923000324205/cann/set_env.sh

cd "${ROOT_DIR}"

export ASCEND_RT_VISIBLE_DEVICES="${DEVICE_ID}"
export TILELANG_DISABLE_CACHE=1

echo "Running regular pytest cases on NPU ${ASCEND_RT_VISIBLE_DEVICES} with ${PYTEST_WORKERS} workers"

if (( $# > 0 )); then
    pytest_targets=("$@")
elif [[ "${CI_SELECT_FROM_GIT:-0}" == 1 || -f "${PR_FILELIST}" ]]; then
    # Check selector behavior; graph uncertainty in this checkout is handled by
    # the selector below through conservative inclusion or a full L0 fallback.
    python -m unittest discover -s "${ROOT_DIR}/.gitcode/scripts/tests"
    base_args=(--merge-sha="${CI_MERGE_SHA:-}")
    if [[ "${CI_SELECT_FROM_GIT:-0}" != 1 ]]; then
        base_args+=(--base-ref="${BASE_REF:-}" --target-branch="${TARGET_BRANCH:-}")
    fi
    base_ref="$(python "${ROOT_DIR}/.gitcode/scripts/select_base_ref.py" --root "${ROOT_DIR}" "${base_args[@]}")"
    selector_args=(
        --root "${ROOT_DIR}"
        --full-test-triggers "${FULL_TEST_TRIGGER_CONFIG}"
    )
    if [[ "${CI_SELECT_FROM_GIT:-0}" != 1 ]]; then
        selector_args+=(--changed-files "${PR_FILELIST}")
    fi
    if [[ -n "${base_ref}" ]]; then
        selector_args+=("--base-ref=${base_ref}")
    fi
    # Capture the command first so selector failures propagate under set -e.
    selection_output="$(python "${ROOT_DIR}/.gitcode/scripts/select_tests.py" "${selector_args[@]}")"
    mapfile -t selection <<< "${selection_output}"
    case "${selection[0]}" in
        full)
            pytest_targets=(tests)
            export OPS_TILELANG_TEST_LEVEL=0
            echo "Full L0 UT selected by changed-file analysis."
            ;;
        incremental)
            pytest_targets=("${selection[@]:1}")
            if (( ${#pytest_targets[@]} == 0 )); then
                echo "Test selector returned an empty incremental scope." >&2
                exit 2
            fi
            echo "Incremental UT on ${#pytest_targets[@]} affected pytest file(s):"
            printf '  %s\n' "${pytest_targets[@]}"
            ;;
        skip)
            echo "No affected executable files; skip UT."
            exit 0
            ;;
        *)
            echo "Invalid test selector result: ${selection[0]}" >&2
            exit 2
            ;;
    esac
else
    pytest_targets=(tests)
fi

# Benchmark regression mode: mirrors scripts/run_test.sh's TK_RUN_BENCHMARK
# branch — single pytest invocation, 1 worker (timing must not share the
# device), default backend (no TILELANG_DEFAULT_TARGET export, so auto and
# pto never compare against the same baseline). Exit 5 ("no tests
# collected") is tolerated, e.g. when the incremental scope has no
# benchmark cases; any regression makes pytest exit non-zero, which is
# propagated to CI.
if [[ "${TK_RUN_BENCHMARK:-0}" == "1" ]]; then
    echo ">>> Benchmark regression on NPU ${ASCEND_RT_VISIBLE_DEVICES} (1 worker, default backend)"
    rc=0
    pytest "${pytest_targets[@]}" -v \
        -n 1 \
        --dist load \
        -m "benchmark" \
        --run-benchmark \
        --benchmark-regression-threshold 0.10 \
        --benchmark-min-delta-us 1.0 || rc=$?
    if (( rc == 5 )); then
        echo "No benchmark case collected in the given scope, skip."
        rc=0
    fi
    exit "${rc}"
fi

# Only PR functional tests opt in. Nightly runs every target.
if [[ "${UT_FAIL_FAST:-0}" == 1 ]]; then
    pytest_targets+=(-x)
fi

run_pytest_for_target() {
    local target="$1"
    local rc=0
    export TILELANG_DEFAULT_TARGET="${target}"
    echo ""
    echo ">>> Running pytest with TILELANG_DEFAULT_TARGET=${TILELANG_DEFAULT_TARGET}"
    pytest "${pytest_targets[@]}" -v \
        -n "${PYTEST_WORKERS}" \
        --dist load \
        -m "not benchmark" || rc=$?
    if (( rc == 5 )); then
        echo "No functional test collected for target: ${target}, skip."
        return 0
    fi
    return "${rc}"
}

UT_TARGETS="${UT_TARGETS:-auto pto}"
overall_status=0
for target in ${UT_TARGETS}; do
    if ! run_pytest_for_target "${target}"; then
        echo ">>> UT FAILED for target: ${target}" >&2
        overall_status=1
        if [[ "${UT_FAIL_FAST:-0}" == 1 ]]; then
            break
        fi
    fi
done

exit ${overall_status}
