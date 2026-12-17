"""Install and run final NER v2 in the given Windows working directory."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GLINER25 = (
    "gliner2 @ https://github.com/fastino-ai/GLiNER2/archive/"
    "5be80525b648a2fb20246958421b885ae9e49fbb.zip"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work_dir", type=Path)
    work = parser.parse_args().work_dir.resolve()
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12) or sys.maxsize < 2**32:
        parser.error("Use 64-bit Python 3.12 on Windows")

    temp = work / "tmp"
    temp.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, TEMP=str(temp), TMP=str(temp))

    venv = work / "venv"
    python = venv / "Scripts" / "python.exe"
    directml, gliner25 = work / "directml", work / "gliner25"
    ready = venv / ".ner-v2-ready"
    try:
        if not python.is_file():
            subprocess.run([sys.executable, "-m", "venv", str(venv)], env=env, check=True)
        if not ready.is_file():
            pip = [str(python), "-m", "pip", "install", "--no-cache-dir"]
            subprocess.run([*pip, "-r", str(HERE / "requirements.txt")], env=env, check=True)
            for target, package in ((directml, "onnxruntime-directml==1.24.4"), (gliner25, GLINER25)):
                subprocess.run([*pip, "--no-deps", "--upgrade", "--target", str(target), package],
                               env=env, check=True)
            ready.touch()
    except subprocess.CalledProcessError as error:
        return error.returncode

    return subprocess.call(
        [str(python), "-B", str(HERE / "run.py"),
         "--cache-dir", str(work / "weights"), "--output", str(work / "results"),
         "--directml-library", str(directml), "--gliner25-library", str(gliner25)],
        env=env,
    )


if __name__ == "__main__":
    raise SystemExit(main())
