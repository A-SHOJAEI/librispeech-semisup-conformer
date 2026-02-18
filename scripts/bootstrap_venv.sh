#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"
GET_PIP_PATH="${ROOT_DIR}/.tmp/get-pip.py"
REQ_FILE="${ROOT_DIR}/requirements.txt"

mkdir -p "${ROOT_DIR}/.tmp"

if [[ ! -d "${VENV_DIR}" ]]; then
  python3 -m venv --without-pip "${VENV_DIR}"
fi

if [[ ! -x "${VENV_DIR}/bin/pip" ]]; then
  if command -v curl >/dev/null 2>&1; then
    curl -fsSL https://bootstrap.pypa.io/get-pip.py -o "${GET_PIP_PATH}"
  elif command -v wget >/dev/null 2>&1; then
    wget -qO "${GET_PIP_PATH}" https://bootstrap.pypa.io/get-pip.py
  else
    echo "ERROR: curl or wget is required to bootstrap pip." >&2
    exit 1
  fi
  "${VENV_DIR}/bin/python" "${GET_PIP_PATH}"
fi

"${VENV_DIR}/bin/pip" install --upgrade pip setuptools wheel
"${VENV_DIR}/bin/pip" install -r "${REQ_FILE}"
