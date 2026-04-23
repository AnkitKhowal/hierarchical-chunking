"""Environment setup for downloading Hugging Face models on locked-down macs.

Imported for side effects from :mod:`hierarchical_rag.__init__`, so these tweaks
happen *before* anything imports ``huggingface_hub`` / ``sentence_transformers``.

Three fixes, all no-ops on other OSes or when already configured:

1. If the sentence-transformer model is already in the HF cache, set
   ``HF_HUB_OFFLINE=1`` so we never touch the network.
2. Disable the new "xet" downloader, which has a sequential-byte-range bug in
   some corporate proxy setups — force the legacy HTTP path instead.
3. On macOS, export the system + root keychains into a stable PEM file and
   point Python's SSL stack at it. Handles corporate proxies that inject a
   custom root CA (which curl picks up automatically but Python doesn't).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_HF_CACHE = Path.home() / ".cache" / "huggingface" / "hub"
_MODEL_DIR = _HF_CACHE / "models--sentence-transformers--all-MiniLM-L6-v2"

if _MODEL_DIR.exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def _setup_macos_ssl() -> None:
    if sys.platform != "darwin":
        return
    if "SSL_CERT_FILE" in os.environ and Path(os.environ["SSL_CERT_FILE"]).is_file():
        return
    cert_path = Path.home() / ".cache" / "hierarchical_rag" / "macos_certs.pem"
    if not cert_path.is_file():
        cert_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with cert_path.open("wb") as f:
                for keychain in (
                    "/Library/Keychains/System.keychain",
                    "/System/Library/Keychains/SystemRootCertificates.keychain",
                ):
                    subprocess.run(
                        ["security", "find-certificate", "-a", "-p", keychain],
                        check=True,
                        stdout=f,
                    )
        except (FileNotFoundError, subprocess.CalledProcessError):
            return
    os.environ["SSL_CERT_FILE"] = str(cert_path)
    os.environ["REQUESTS_CA_BUNDLE"] = str(cert_path)


_setup_macos_ssl()
