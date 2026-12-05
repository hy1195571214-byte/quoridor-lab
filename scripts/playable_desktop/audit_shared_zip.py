"""Verify the public desktop archive before uploading it."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import pickletools
import re
import sys
from zipfile import ZipFile


TEXT_SUFFIXES = {".css", ".html", ".js", ".json", ".md", ".py", ".sh", ".svg", ".toml", ".txt"}
MEDIA_SUFFIXES = {".mp3", ".png", ".pt"}
PATTERNS = {
    "assistant tool or editor metadata": r"\b(?:ChatGPT|OpenAI|Codex|Claude|Anthropic|Copilot|ChatCut|Gemini|DeepSeek)\b|\.cursor[/\\]",
    "conversation metadata": r'(?:"role"\s*:\s*"(?:assistant|user|system)"|<\|(?:assistant|user|system)\|>|(?:chat|conversation|thread)[_-](?:transcript|history|id))',
    "local path": r'(?:/(?:Users|Volumes|private/tmp|var/folders|home|mnt|scratch|root)/[^\s"<>()]+|[a-z]:\\{1,2}(?:Users|Temp|ProgramData)\\)',
    "credential-like text": r"\b(?:gh[pousr]_[A-Za-z0-9]{26,}|sk-(?:proj-)?[A-Za-z0-9_-]{20,}|AKIA[A-Z0-9]{16}|AIza[A-Za-z0-9_-]{35})\b|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----",
}
PATTERNS = {label: re.compile(pattern, re.IGNORECASE) for label, pattern in PATTERNS.items()}


def check_text(name, text):
    for label, pattern in PATTERNS.items():
        if pattern.search(text):
            raise ValueError(f"Found {label} in {name}")


def check_weights(name, data):
    with ZipFile(BytesIO(data)) as weights:
        for member in weights.namelist():
            if member.endswith(".pkl"):
                literals = [value for _, value, _ in pickletools.genops(weights.read(member))
                            if isinstance(value, str)]
                check_text(name, "\n".join(literals))


def audit(path):
    with ZipFile(path) as archive:
        if archive.comment or archive.testzip() is not None:
            raise ValueError("Unexpected ZIP comment or invalid ZIP entry")
        prefix = path.stem + "/"
        digests = {}
        manifest = None
        roots = set()
        for item in archive.infolist():
            name = item.filename.removeprefix(prefix)
            entry = PurePosixPath(name)
            if (name == item.filename or any(part.startswith(".") for part in entry.parts)
                    or item.extra or item.comment):
                raise ValueError(f"Unexpected archive entry or metadata for {name}")
            roots.add(entry.parts[0])
            if name == "app/PACKAGE_MANIFEST.json":
                manifest = json.loads(archive.read(item))
                continue
            data = archive.read(item)
            digests[name] = sha256(data).hexdigest()
            if entry.suffix in TEXT_SUFFIXES or entry.name == "Dockerfile":
                text = data.decode("utf-8")
                check_text(name, text)
                if name == "Start-Here.html" and ('lang="en"' not in text or re.search(r"[\u3400-\u9fff]", text)):
                    raise ValueError("The startup guide is not fully in English")
            elif entry.suffix == ".pt":
                check_weights(name, data)
            elif entry.suffix not in MEDIA_SUFFIXES:
                raise ValueError(f"Unexpected file type in {name}")
        if roots != {"app", "Start-Here.html"} or not manifest or manifest["files"] != digests:
            raise ValueError("The archive does not match its release manifest")
    print(f"Audited {len(digests) + 1} files in the shared desktop ZIP.")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
