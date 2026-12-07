"""Exercise an extracted desktop ZIP through its platform's normal launcher."""

import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import Request, urlopen


def check(package, log, guide_command=None, new_ui=False):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    origin = f"http://127.0.0.1:{port}"
    if guide_command:
        package = package / "app"
        command = (["powershell.exe", "-NoProfile", "-NonInteractive", "-Command"]
                   if os.name == "nt" else ["/bin/sh", "-c"])
        command.append(f"{guide_command} --port {port}")
    elif os.name == "nt":
        command = ["cmd.exe", "/d", "/c", "Start-Quoridor-Lab.cmd"]
    elif (package / "app/start.sh").is_file():
        package = package / "app"
        command = ["/bin/sh", str(package / "start.sh")]
    else:
        command = [str(package / "Start-Quoridor-Lab.command")]
    if not guide_command:
        command += ["--port", str(port)]

    def request(path, data=None):
        req = Request(origin + path)
        if data is not None:
            req.data = json.dumps(data).encode("utf-8")
            req.add_header("Content-Type", "application/json")
        return urlopen(req, timeout=20)

    def fetch(path, data=None):
        with request(path, data) as response:
            return json.load(response)

    server = subprocess.Popen(command, cwd=package, stdout=log, stderr=subprocess.STDOUT, start_new_session=os.name != "nt")
    try:
        deadline = monotonic() + 540
        while True:
            try:
                if fetch("/api/health")["ok"]:
                    break
            except (URLError, TimeoutError):
                if server.poll() is not None:
                    raise RuntimeError(f"Launcher stopped early with exit code {server.returncode}")
                if monotonic() >= deadline:
                    raise RuntimeError("Launcher did not serve the health endpoint within nine minutes")
                sleep(1)

        for route in ("/", "/training", "/arena"):
            with request(route) as response:
                assert response.headers.get_content_type() == "text/html", route
                html = response.read().decode("utf-8")
                assert '<div id="root"' in html, route

        for suffix, media_type in [("js", "text/javascript"), ("css", "text/css")]:
            assets = re.findall(rf'["\'](/assets/[^"\']+\.{suffix})["\']', html)
            assert assets
            if new_ui and suffix == "css":
                assert len(assets) >= 2
            for asset in assets:
                with request(asset) as response:
                    assert response.headers.get_content_type() == media_type, asset
                    if new_ui and suffix == "js":
                        assert b"QUORIDOR ARENA" in response.read(), asset

        arena = fetch("/arena-results.json")["standings"]
        assert arena["games"] == 50600 and len(arena["ratings"]) == 23
        training = fetch("/api/training/runs")
        if new_ui:
            assert training["training_controls"] is False
        course = training["phase1_course"]
        assert course["preview"] and course["phase3"]["round"] == 1659
        assert fetch("/api/training/arena")["phase1_course"]["az_benchmark"]["reference_ratings"]

        agents = ("mlp", "cnn", "search_easy", "search_medium", "search_hard")
        available = {agent["id"] for agent in fetch("/api/agents")["agents"] if agent["available"]}
        assert set(agents) <= available
        moves = ["e2"]
        for agent in (*agents, "mlp", "cnn"):
            position = {"moves": moves}
            state = fetch("/api/state", position)
            decision = fetch(f"/api/agents/{agent}/move", position)
            assert state["action_mask"][decision["action_id"]], decision
            if agent in ("mlp", "cnn"):
                assert decision["source"] == f"local:{agent}", decision
                assert decision["metadata"]["checkpoint_update"] == 1659, decision
                assert 0 < decision["metadata"]["simulations"] <= 64, decision
            moves.append(decision["notation"])
            print(f"{agent}: {decision['notation']}", flush=True)

        record = fetch("/api/records", {"moves": moves})
        assert fetch(f"/api/records/{record['id']}")["record"]["moves"] == moves
        assert (package / "runtime" / "records.sqlite3").is_file()
        print(f"Passed the game, training snapshot, Arena and record checks on {sys.platform}.", flush=True)
    finally:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(server.pid), "/T", "/F"], stdout=log, stderr=subprocess.STDOUT)
        elif server.poll() is None:
            import signal

            os.killpg(server.pid, signal.SIGTERM)
        server.wait(timeout=20)


if __name__ == "__main__":
    package = Path(sys.argv[1]).resolve()
    log_path = package.parent / "launcher.log"
    with log_path.open("wb") as log:
        try:
            guide_command = None
            if "--from-guide" in sys.argv[2:]:
                guide_command = subprocess.check_output(
                    ["node", str(Path(__file__).with_name("guide-command.mjs")), str(package / "Start-Here.html")],
                    encoding="utf-8",
                ).strip()
            check(package, log, guide_command, new_ui="--new-ui" in sys.argv[2:])
        except Exception:
            print(log_path.read_text(encoding="utf-8", errors="replace"), file=sys.stderr)
            raise
