from hashlib import sha256
from pathlib import Path

BUFFER_SIZE = 1024 * 1024


def calculate_file_hash(
    file_path: str | Path,
) -> str:
    """
    Calculate the SHA-256 hash of a file.

    The hash is based on file contents rather than
    the filename so identical documents can be detected
    even if they have different names.
    """

    path = Path(file_path)

    digest = sha256()

    with path.open("rb") as file:
        while chunk := file.read(BUFFER_SIZE):
            digest.update(chunk)

    return digest.hexdigest()
