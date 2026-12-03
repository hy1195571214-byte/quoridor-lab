# Quoridor Lab 体验包 · {platform}

包含第 1659 轮 MLP、CNN 对弈权重、三档搜索型 AI、训练快照和 23 名策略的 Arena Elo 排行。两种模型均在 CPU 上运行。

1. 完整解压 ZIP 到可写目录。
2. 安装适合本机的 [Python 3.12](https://www.python.org/downloads/release/python-31210/)。{python_note}
3. {startup}
4. 首次启动会联网安装依赖。看到本地地址后，打开 [对弈大厅](http://127.0.0.1:8000/)、[训练看板](http://127.0.0.1:8000/training) 或 [Arena Elo 排行](http://127.0.0.1:8000/arena)。保持终端窗口打开，按 Ctrl+C 停止服务。

对弈记录保存到 `runtime/`，依赖保存到此目录下的 `.venv/`。`PACKAGE_MANIFEST.json` 列出了包内文件的 SHA-256 校验值。

## English quick start

Extract the ZIP to a writable folder and install [Python 3.12](https://www.python.org/downloads/release/python-31210/). {english_start} The first launch downloads CPU dependencies. Keep the terminal open and visit [http://127.0.0.1:8000/](http://127.0.0.1:8000/). Both the MLP and CNN use the bundled round-1659 weights.
