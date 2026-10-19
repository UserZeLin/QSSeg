"""Build a clean deployment release: clear notebooks and exclude run outputs."""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = {'cache', 'demo_outputs', 'outputs', 'expected', '__pycache__', '.venv', '.git', '.ipynb_checkpoints'}


def files():
    return sorted(path for path in ROOT.rglob('*') if path.is_file()
                  and not any(part in EXCLUDED for part in path.relative_to(ROOT).parts)
                  and path.name != 'manifest.json')


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            result.update(chunk)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--zip', action='store_true', help='Also create a ZIP beside this directory')
    args = parser.parse_args()
    notebook_paths = sorted((ROOT/'notebooks').glob('*.ipynb'))
    for notebook_path in notebook_paths:
        notebook = json.loads(notebook_path.read_text(encoding='utf-8'))
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                cell['outputs'] = []
                cell['execution_count'] = None
            for key in ['execution', 'ExecuteTime']:
                cell.get('metadata', {}).pop(key, None)
        for key in ['display_encoding', 'widgets', 'execution']:
            notebook['metadata'].pop(key, None)
        notebook_path.write_bytes((json.dumps(notebook, ensure_ascii=False, indent=1)+'\n').encode('utf-8'))
    entries = [dict(path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size, sha256=digest(path)) for path in files()]
    manifest = dict(algorithm='SHA256', release_type='clean_deployment', files=entries, total_bytes=sum(row['bytes'] for row in entries),
                    excluded_directories=sorted(EXCLUDED))
    (ROOT/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print('Manifest:', len(entries), 'files;', round(manifest['total_bytes']/2**20, 2), 'MiB')
    for notebook_path in notebook_paths:
        print('Notebook:', notebook_path.name, round(notebook_path.stat().st_size/2**20, 2), 'MiB')
    if args.zip:
        destination = ROOT.with_suffix('.zip')
        with zipfile.ZipFile(destination, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for path in files()+[ROOT/'manifest.json']:
                archive.write(path, ROOT.name+'/'+path.relative_to(ROOT).as_posix())
        print('ZIP:', destination.name, round(destination.stat().st_size/2**20, 2), 'MiB')


if __name__ == '__main__':
    main()
