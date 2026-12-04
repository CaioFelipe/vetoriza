"""Baixa o binário oficial do potrace 1.16 (GPL, potrace.sourceforge.net) para ~/.vetoriza/potrace.

    vetoriza-setup          # ou: python -m vetoriza.setup_potrace

O vetoriza chama esse download sozinho na primeira vez que precisa traçar (ensure_potrace);
rodar antes só evita a espera. Em Linux/macOS também serve `apt install potrace` /
`brew install potrace` (fica no PATH). O potrace roda como programa separado (GPL), não é
embutido no vetoriza.
"""
from __future__ import annotations

import io
import platform
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://potrace.sourceforge.net/download/1.16/"
DEST = Path.home() / ".vetoriza" / "potrace"


def _asset() -> str:
    s, m = platform.system(), platform.machine().lower()
    if s == "Windows":
        return "potrace-1.16.win64.zip" if "64" in m else "potrace-1.16.win32.zip"
    if s == "Darwin":
        return "potrace-1.16.mac-x86_64.tar.gz"
    if s == "Linux" and m in ("x86_64", "amd64"):
        return "potrace-1.16.linux-x86_64.tar.gz"
    raise SystemExit(f"Sem binário pronto para {s}/{m}: instale potrace pelo gerenciador de pacotes.")


def download() -> str:
    """Baixa e extrai o binário; devolve o caminho do executável."""
    name = _asset()
    print(f"baixando {BASE + name} ...", file=sys.stderr)
    req = urllib.request.Request(BASE + name, headers={"User-Agent": "vetoriza-setup"})
    data = urllib.request.urlopen(req, timeout=120).read()
    DEST.mkdir(parents=True, exist_ok=True)
    if name.endswith(".zip"):
        zipfile.ZipFile(io.BytesIO(data)).extractall(DEST)
    else:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as t:
            t.extractall(DEST, filter="data") if sys.version_info >= (3, 12) else t.extractall(DEST)
    for p in DEST.rglob("potrace*"):
        if p.is_file() and p.name in ("potrace", "potrace.exe"):
            p.chmod(0o755)
            return str(p)
    raise SystemExit("download ok, mas o executável não foi encontrado")


def main() -> None:
    from .trace import potrace_exe
    if (exe := potrace_exe()):
        print(f"potrace já disponível: {exe}")
        return
    print(f"ok: {download()}")


if __name__ == "__main__":
    main()
