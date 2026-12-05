"""Build the desktop variants from the published December 3 playable ZIP."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import stat
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parents[1]
RELEASE = "Quoridor-Lab-Playable-2026-12-03"
ORIGINAL_SHA256 = "b818cda5b2b46e1675c1d93762c43934a59cbabf864c8c3b027eb6bd5af43dc2"
MONITOR = "backend/quoridor_lab/phase1_monitor.py"
COURSE = "model-data/training-snapshot/course.json"
SHARED = "Windows-macOS"
VARIANTS = {
    "Windows-x64": {
        "platform": "Windows x64",
        "python_note": "选择 64 位安装包，启用 Python Launcher 或勾选 Add Python to PATH。",
        "startup": "双击 `Start-Quoridor-Lab.cmd`。",
        "english_start": "Use the Windows 64-bit installer and enable the Python launcher or PATH. Double-click `Start-Quoridor-Lab.cmd`.",
    },
    SHARED: {},
    "macOS-Terminal": {
        "platform": "macOS · Terminal",
        "python_note": "支持 Apple 芯片和 Intel 芯片，可使用官方的 universal2 安装包。",
        "startup": "打开解压目录中的 `Start-Here.html`，复制页面上的命令到终端并按回车。校验清单中的路径相对于整个体验包目录。",
        "english_start": "Open `Start-Here.html` and run the displayed command in Terminal.",
    },
    "macOS": {
        "platform": "macOS",
        "python_note": "支持 Apple 芯片和 Intel 芯片，可使用官方的 universal2 安装包。",
        "startup": "双击 `Start-Quoridor-Lab.command`。若 Finder 拦截启动脚本，在解压目录的终端里运行 `sh Start-Quoridor-Lab.command`。",
        "english_start": "Use a native Python on Apple Silicon or Intel. Double-click `Start-Quoridor-Lab.command` or run `sh Start-Quoridor-Lab.command` from Terminal in the extracted folder.",
    },
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def export_course_snapshot(content):
    course = json.loads(content)
    for stage in course["stages"]:
        for promotion in stage.get("promotion", {}).values():
            adjustment = promotion.get("adjustment")
            if adjustment and (checkpoint := adjustment.get("checkpoint")):
                path = PurePosixPath(checkpoint)
                if path.is_absolute():
                    adjustment["checkpoint"] = path.name
    return (json.dumps(course, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def package(source, output, variant):
    if digest(source.read_bytes()) != ORIGINAL_SHA256:
        raise ValueError("The source ZIP does not match the published Linux bundle.")
    prefix = RELEASE + "/"
    with ZipFile(source) as original:
        files = {
            name.removeprefix(prefix): original.read(name)
            for name in original.namelist()
            if name.startswith(prefix) and not name.endswith("/")
        }
    manifest = json.loads(files.pop("PACKAGE_MANIFEST.json"))
    if {name: digest(content) for name, content in files.items()} != manifest["files"]:
        raise ValueError("The source ZIP and its internal manifest differ.")

    before = files[MONITOR].decode("utf-8").replace("\r\n", "\n")
    after = (REPO / "training/quoridor_lab/phase1_monitor.py").read_text(encoding="utf-8")
    if before == after or "\nimport fcntl\n" in after:
        raise ValueError("The packaged read-only dashboard needs the Windows compatibility fix.")
    files[MONITOR] = after.encode("utf-8")
    files["start.py"] = files["start.py"].replace(
        b"import argparse\n",
        b"import argparse\nimport mimetypes\n",
        1,
    ).replace(
        b"def create_preview():\n",
        b'def create_preview():\n    mimetypes.add_type("text/javascript", ".js")\n'
        b'    mimetypes.add_type("text/css", ".css")\n',
        1,
    )
    if variant == SHARED:
        files["README.md"] = (TOOLS / "README-desktop.md").read_bytes()
        files[COURSE] = export_course_snapshot(files[COURSE])
    else:
        template = (TOOLS / "README.md").read_text(encoding="utf-8")
        files["README.md"] = template.format(**VARIANTS[variant]).encode("utf-8")
    files["launch.py"] = (TOOLS / "launch.py").read_bytes()
    has_guide = variant in {"macOS-Terminal", SHARED}
    is_mac = variant.startswith("macOS") or has_guide
    launcher = "Start-Quoridor-Lab.command" if is_mac else "Start-Quoridor-Lab.cmd"
    script = (TOOLS / launcher).read_text(encoding="ascii")
    if has_guide:
        files["start.sh"] = script.encode("ascii")
        files = {f"app/{name}": content for name, content in files.items()}
        guide = "Start-Here-Desktop.html" if variant == SHARED else "Start-Here.html"
        files["Start-Here.html"] = (TOOLS / guide).read_bytes()
    else:
        files[launcher] = (script if is_mac else script.replace("\n", "\r\n")).encode("ascii")

    manifest["platform"] = variant
    manifest["source_sha256"] = ORIGINAL_SHA256
    manifest["files"] = {name: digest(content) for name, content in sorted(files.items())}
    manifest_name = "app/PACKAGE_MANIFEST.json" if has_guide else "PACKAGE_MANIFEST.json"
    files[manifest_name] = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    folder = f"{RELEASE}-{variant}"
    output.mkdir(parents=True, exist_ok=True)
    destination = output / f"{folder}.zip"
    with ZipFile(destination, "w", compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for name, content in sorted(files.items()):
            entry = ZipInfo(f"{folder}/{name}", date_time=(2026, 12, 3, 0, 0, 0))
            mode = 0o755 if name.endswith(".command") else 0o644
            entry.external_attr = (stat.S_IFREG | mode) << 16
            entry.create_system = 3
            archive.writestr(entry, content, ZIP_DEFLATED, compresslevel=9)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--platform", choices=VARIANTS)
    args = parser.parse_args()
    for platform in [args.platform] if args.platform else VARIANTS:
        print(package(args.source, args.output, platform))
