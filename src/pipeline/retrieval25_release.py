"""Standard-library-only verification of the actual source delivery."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[2]
manifest=json.loads((root/'retrieval25_release_manifest.json').read_text(encoding='utf-8'))
for name,wanted in manifest['files'].items():
    path=root/name
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=wanted:raise SystemExit('Release mismatch: '+name)
print(f'Retrieval25 release verified: {len(manifest["files"])} files')
