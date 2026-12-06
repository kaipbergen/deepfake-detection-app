import hashlib
import os
import urllib.error

import pytest

from scripts.download_weights import DownloadError, download, main


class FakeResponse:
    """Minimal stand-in for the object returned by urllib.request.urlopen."""

    def __init__(self, data: bytes, status: int = 200):
        self._data = data
        self._offset = 0
        self.status = status

    def read(self, size: int) -> bytes:
        chunk = self._data[self._offset:self._offset + size]
        self._offset += len(chunk)
        return chunk

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


@pytest.fixture
def fake_payload():
    return b"not-really-a-pytorch-checkpoint" * 100


def test_download_writes_file_and_returns_dest(tmp_path, monkeypatch, fake_payload):
    dest = tmp_path / "weights.pth"
    monkeypatch.setattr(
        "scripts.download_weights.urllib.request.urlopen",
        lambda url: FakeResponse(fake_payload),
    )

    result = download("https://example.invalid/weights.pth", str(dest))

    assert result == str(dest)
    assert dest.read_bytes() == fake_payload


def test_download_verifies_checksum_and_succeeds(tmp_path, monkeypatch, fake_payload):
    dest = tmp_path / "weights.pth"
    digest = hashlib.sha256(fake_payload).hexdigest()
    monkeypatch.setattr(
        "scripts.download_weights.urllib.request.urlopen",
        lambda url: FakeResponse(fake_payload),
    )

    download("https://example.invalid/weights.pth", str(dest), sha256=digest.upper())

    assert dest.read_bytes() == fake_payload


def test_download_rejects_checksum_mismatch_and_leaves_no_file(tmp_path, monkeypatch, fake_payload):
    dest = tmp_path / "weights.pth"
    monkeypatch.setattr(
        "scripts.download_weights.urllib.request.urlopen",
        lambda url: FakeResponse(fake_payload),
    )

    with pytest.raises(DownloadError, match="Checksum mismatch"):
        download("https://example.invalid/weights.pth", str(dest), sha256="0" * 64)

    assert not dest.exists()
    assert os.listdir(tmp_path) == []


def test_download_refuses_to_overwrite_without_force(tmp_path, monkeypatch, fake_payload):
    dest = tmp_path / "weights.pth"
    dest.write_bytes(b"existing checkpoint")
    monkeypatch.setattr(
        "scripts.download_weights.urllib.request.urlopen",
        lambda url: FakeResponse(fake_payload),
    )

    with pytest.raises(DownloadError, match="already exists"):
        download("https://example.invalid/weights.pth", str(dest))

    assert dest.read_bytes() == b"existing checkpoint"


def test_download_force_overwrites_existing_file(tmp_path, monkeypatch, fake_payload):
    dest = tmp_path / "weights.pth"
    dest.write_bytes(b"stale checkpoint")
    monkeypatch.setattr(
        "scripts.download_weights.urllib.request.urlopen",
        lambda url: FakeResponse(fake_payload),
    )

    download("https://example.invalid/weights.pth", str(dest), force=True)

    assert dest.read_bytes() == fake_payload


def test_download_raises_on_network_error(tmp_path, monkeypatch):
    dest = tmp_path / "weights.pth"

    def raise_url_error(url):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr("scripts.download_weights.urllib.request.urlopen", raise_url_error)

    with pytest.raises(DownloadError, match="Download failed"):
        download("https://example.invalid/weights.pth", str(dest))

    assert not dest.exists()
    assert os.listdir(tmp_path) == []


def test_main_requires_url(monkeypatch, capsys):
    monkeypatch.delenv("DEEPGUARD_WEIGHTS_URL", raising=False)

    exit_code = main([])

    assert exit_code == 2
    assert "no URL given" in capsys.readouterr().err


def test_main_downloads_successfully(tmp_path, monkeypatch, fake_payload):
    dest = tmp_path / "weights.pth"
    monkeypatch.setattr(
        "scripts.download_weights.urllib.request.urlopen",
        lambda url: FakeResponse(fake_payload),
    )

    exit_code = main(["--url", "https://example.invalid/weights.pth", "--output", str(dest)])

    assert exit_code == 0
    assert dest.read_bytes() == fake_payload
