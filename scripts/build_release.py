"""Build a runtime manifest; preserve README and notebook bytes unchanged."""
from pathlib import Path
import argparse, hashlib, json, zipfile

ROOT=Path(__file__).resolve().parents[1]
EXCLUDED={'.git','cache','demo_outputs','outputs','expected','__pycache__','.venv','.ipynb_checkpoints'}

def files():
    return sorted(p for p in ROOT.rglob('*') if p.is_file()
                  and not set(p.relative_to(ROOT).parts)&EXCLUDED
                  and p.name!='manifest.json' and p.suffix not in {'.pyc','.pyo','.nbc','.nbi'})

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zip',action='store_true',help='Also write a ZIP beside this repository')
    args=parser.parse_args()
    entries=[dict(path=p.relative_to(ROOT).as_posix(),bytes=p.stat().st_size,sha256=digest(p)) for p in files()]
    manifest=dict(algorithm='SHA256',release_type='clean_deployment',files=entries,
                  total_bytes=sum(x['bytes'] for x in entries),excluded_directories=sorted(EXCLUDED))
    (ROOT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    if args.zip:
        with zipfile.ZipFile(ROOT.with_suffix('.zip'),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
            for p in files()+[ROOT/'manifest.json']:archive.write(p,ROOT.name+'/'+p.relative_to(ROOT).as_posix())
    print('Manifest:',len(entries),'files;',round(manifest['total_bytes']/2**20,2),'MiB')

if __name__=='__main__':main()
