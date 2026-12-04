import subprocess
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import urlopen

VERSION_URL = "http://127.0.0.1:11434/api/version"


def _ollama_ready() -> bool:
    try:
        with urlopen(VERSION_URL, timeout=1):
            return True
    except TimeoutError:
        return False
    except URLError as error:
        if isinstance(error.reason, (ConnectionRefusedError, TimeoutError)):
            return False
        raise


def ensure_ollama_running() -> None:
    if _ollama_ready():
        return

    try:
        subprocess.run(
            ["open", "-g", "-a", "Ollama"],
            check=True,
            timeout=5,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        raise RuntimeError("Could not open the local Ollama app.") from error

    deadline = monotonic() + 15
    while monotonic() < deadline:
        if _ollama_ready():
            return
        sleep(0.25)

    raise RuntimeError("Ollama did not become ready at 127.0.0.1:11434.")