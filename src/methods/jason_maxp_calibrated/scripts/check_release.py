"""Read-only release integrity check. Works from any cwd, standard library only."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
manifest=json.loads((root/'release_manifest.json').read_text(encoding='utf-8'))
for name,expected in manifest['files'].items():
    path=root/name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise SystemExit('RELEASE HASH MISMATCH: '+name)
print(f"Release verified: {len(manifest['files'])} files")
