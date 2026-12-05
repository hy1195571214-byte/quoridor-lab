"""Install the playable bundle's local runtime and start the game server."""

import os
from pathlib import Path
import platform
import subprocess
import sys
import venv


ROOT = Path(__file__).resolve().parent
CPU_INDEX = "https://download.pytorch.org/whl/cpu"

RUNTIMES = {
    ("Windows", "amd64"): ("2.9.1", CPU_INDEX, []),
    ("Darwin", "arm64"): ("2.9.1", None, []),
    ("Darwin", "x86_64"): ("2.2.2", None, ["numpy==1.26.4"]),
}


def install_runtime(env_dir, python, system, machine, torch_version, torch_index, backend_requirements):
    ready = env_dir / ".quoridor-runtime"
    version = f"{system} {machine} {platform.python_version()} torch {torch_version}\n"
    env_dir.mkdir(parents=True, exist_ok=True)
    with (env_dir / ".setup.lock").open("a+b") as lock:
        try:
            if system == "Windows":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise OSError("Another Quoridor window is setting up this copy. Wait for it to finish.") from error

        if python.is_file() and ready.is_file() and ready.read_text(encoding="ascii") == version:
            return

        ready.unlink(missing_ok=True)
        print("Preparing the local CPU runtime. The first launch needs internet access.", flush=True)
        venv.EnvBuilder(symlinks=system != "Windows", with_pip=True).create(env_dir)
        pip = [str(python), "-X", "utf8", "-m", "pip", "install", "--disable-pip-version-check"]
        index_options = ["--index-url", torch_index] if torch_index else []
        subprocess.run([*pip, f"torch=={torch_version}", *index_options], cwd=ROOT, check=True)
        subprocess.run([*pip, *backend_requirements, "./backend"], cwd=ROOT, check=True)
        subprocess.run([str(python), "-c", "import torch, quoridor_lab.api"], cwd=ROOT, check=True)
        ready.write_text(version, encoding="ascii")


def main():
    if sys.version_info[:2] != (3, 12):
        raise ValueError("Install Python 3.12 for this computer, then run the launcher again.")

    system = platform.system()
    machine = platform.machine().lower()
    runtime = RUNTIMES.get((system, machine))
    if runtime is None:
        raise ValueError(f"This launcher does not support {system} / {machine}.")

    env_dir = ROOT / ".venv" / f"{system.lower()}-{machine}"
    python = env_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    install_runtime(env_dir, python, system, machine, *runtime)
    print("Open the local address shown below in your browser. Press Ctrl+C to stop.", flush=True)
    return subprocess.call([str(python), "-X", "utf8", str(ROOT / "start.py"), *sys.argv[1:]], cwd=ROOT)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Quoridor Lab setup failed. {error}", file=sys.stderr)
        sys.exit(1)
