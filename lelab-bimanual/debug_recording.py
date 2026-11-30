"""Exercise the bimanual recording path with simulated devices."""

import argparse
from pathlib import Path
from tempfile import mkdtemp

from run_bimanual import ROOT, prepare_environment

TEST_FILE = ROOT / "app" / "tests" / "test_bimanual_recording.py"
TEST_CASE = "test_two_real_episodes_plus_partial_last_with_three_videos"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", action="store_true", help="Enter Pdb at the start of the test.")
    args = parser.parse_args()

    runs = ROOT / "work" / "offline-debug"
    runs.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix="recording-", dir=runs))
    prepare_environment(run / "runtime")
    pytest_root = run / "pytest"
    print(f"Test artifacts: {pytest_root}", flush=True)

    import pytest

    pytest_args = [
        "-q",
        "-p",
        "no:cacheprovider",
        "--basetemp",
        str(pytest_root),
        f"{TEST_FILE}::{TEST_CASE}",
    ]
    if args.trace:
        pytest_args.append("--trace")
    return int(pytest.main(pytest_args))


if __name__ == "__main__":
    raise SystemExit(main())
