# Quoridor Lab · Playable desktop bundle

Install Python 3.12 on Windows x64, Apple silicon, or Intel Mac. On Windows, enable the Python Launcher in the 64-bit installer. On macOS, use the universal2 installer. [Download Python 3.12](https://www.python.org/downloads/release/python-31210/)

1. Extract the entire ZIP to a folder you can write to.
2. Open `Start-Here.html` and copy the launch command for your operating system.
3. Paste the command into PowerShell on Windows or Terminal on macOS and press Enter. The first launch downloads CPU dependencies.
4. When the server is ready, open `http://127.0.0.1:8000/` in your browser. Press Ctrl+C in the terminal to stop the server.

The bundle includes the round-1659 MLP and CNN models, three search AI difficulties, a training snapshot, and the Arena standings for 23 strategies. Game records created on this device are saved in `app/runtime/`. The SHA-256 paths in `app/PACKAGE_MANIFEST.json` are relative to the root of the extracted bundle.
