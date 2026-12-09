"""Extract only the requested deciphered dataset; never execute archive content."""
from pathlib import Path, PurePosixPath
import zipfile
from obc_lt.common import file_hash, save_json


def extract_deciphered(archive, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(archive) as z:
        for item in z.infolist():
            parts = PurePosixPath(item.filename.replace('\\', '/')).parts
            if '..' in parts or item.filename.startswith('/'):
                raise ValueError('Unsafe ZIP member: ' + item.filename)
            if 'deciphered' not in parts or '__MACOSX' in parts:
                continue
            pos = parts.index('deciphered')
            relative = Path(*parts[pos:])
            target = destination / relative
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = z.read(item)  # ZIP CRC is verified by zipfile.
            if target.exists():
                if target.read_bytes() != payload:
                    raise FileExistsError('Refusing to overwrite raw file: ' + str(target))
            else:
                target.write_bytes(payload)
            count += 1
    result = {'archive_sha256': file_hash(archive), 'archive_bytes': Path(archive).stat().st_size,
              'extracted_files': count, 'scope': 'deciphered only; other ZIP members retained in archive'}
    save_json(destination.parent.parent / 'meta' / 'archive.json', result)
    return result
