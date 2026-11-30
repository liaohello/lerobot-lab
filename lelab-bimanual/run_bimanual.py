"""Start LeLab using the LeRobot source at the repository root."""

import argparse
import importlib.util
import os
import sys
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP_SOURCE = ROOT / "app"
LEROBOT_SOURCE = ROOT.parent / "src"


def prepare_environment(data_root: Path) -> None:
    """Set local paths before loading either project's Python modules."""
    data_root = data_root.expanduser().resolve()
    hub_home = data_root / "hf"
    runtime_paths = {
        "HF_LEROBOT_HOME": hub_home,
        "HF_LEROBOT_CALIBRATION": hub_home / "calibration",
        "LELAB_SESSION_DIAGNOSTICS_DIR": data_root / "diagnostics",
    }
    for name, directory in runtime_paths.items():
        directory.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(directory)

    source_paths = [str(APP_SOURCE), str(LEROBOT_SOURCE)]
    sys.path[:0] = source_paths
    inherited_path = os.environ.get("PYTHONPATH")
    if inherited_path:
        source_paths.append(inherited_path)
    os.environ["PYTHONPATH"] = os.pathsep.join(source_paths)
    os.chdir(ROOT)

    print(f"Python: {sys.executable}", flush=True)
    lerobot_version = version("lerobot")
    if lerobot_version != "0.7.0":
        raise RuntimeError(f"Use an interpreter with LeRobot 0.7.0 installed, found {lerobot_version}")
    print(f"LeRobot version: {lerobot_version}", flush=True)
    for package, source_root in (("lelab", APP_SOURCE), ("lerobot", LEROBOT_SOURCE)):
        spec = importlib.util.find_spec(package)
        origin = Path(spec.origin).resolve() if spec and spec.origin else None
        if origin is None or not origin.is_relative_to(source_root.resolve()):
            raise RuntimeError(f"Expected {package} under {source_root}, found {origin}")
        print(f"{package}: {origin}", flush=True)
    print(f"Runtime data: {data_root}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=os.environ.get("LELAB_BIMANUAL_HOME") or ROOT / "work" / "runtime",
        help="Root containing hf/ and diagnostics/. Defaults to work/runtime.",
    )
    parser.add_argument("--port", type=int, default=os.environ.get("LELAB_PORT", "18080"))
    parser.add_argument(
        "--check",
        action="store_true",
        help="Load the application and show its configuration without starting Uvicorn.",
    )
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    prepare_environment(args.data_root)
    from lelab.safety import follower_safety_kwargs
    from lelab.server import FRONTEND_DIST, app

    if not (FRONTEND_DIST / "index.html").is_file():
        raise FileNotFoundError(f"Missing frontend build under {FRONTEND_DIST}")
    print(f"Frontend: {FRONTEND_DIST}", flush=True)
    print(f"Follower limits: {follower_safety_kwargs()}", flush=True)
    if args.check:
        return 0

    import uvicorn

    print(f"Bimanual recording: http://127.0.0.1:{args.port}/bimanual", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
