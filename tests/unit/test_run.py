import hashlib

from odins_eye.utils.run import sha256_file


def test_sha256_file_matches_hashlib_on_a_multi_chunk_file(tmp_path):
    data = bytes(range(256)) * 9000  # > 2 MiB, so several 1 MiB chunks
    path = tmp_path / "blob.bin"
    path.write_bytes(data)
    assert sha256_file(path) == hashlib.sha256(data).hexdigest()
