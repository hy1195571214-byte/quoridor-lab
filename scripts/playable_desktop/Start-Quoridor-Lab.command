#!/bin/sh
set -eu

package_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
PATH="$PATH:/opt/homebrew/bin:/usr/local/bin:/Library/Frameworks/Python.framework/Versions/3.12/bin"
export PATH

if ! command -v python3.12 >/dev/null 2>&1; then
    echo "Install Python 3.12 from https://www.python.org/downloads/release/python-31210/" >&2
    exit 1
fi
exec python3.12 "$package_dir/launch.py" "$@"
