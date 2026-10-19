"""Execute and save all real Jupyter outputs, using a chosen local Python."""
from pathlib import Path
import argparse
import json
import os
import sys
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--python', default=sys.executable, help='Python executable containing ipykernel and inference dependencies')
    parser.add_argument('--notebook', default='notebooks/01_end_to_end_demo.ipynb',
                        help='Repository-relative notebook path (Chinese or English walkthrough)')
    args = parser.parse_args()
    kernel_folder = ROOT/'cache/kernels/qgslic-demo'
    kernel_folder.mkdir(parents=True, exist_ok=True)
    (kernel_folder/'kernel.json').write_text(json.dumps(dict(
        argv=[args.python, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
        display_name='Python (QGSLIC)', language='python')), encoding='utf-8')
    specs = KernelSpecManager(kernel_dirs=[str(kernel_folder.parent)])
    manager = KernelManager(kernel_name='qgslic-demo', kernel_spec_manager=specs,
                            connection_file=str(ROOT/'cache/kernel-connection.json'))
    path = (ROOT/args.notebook).resolve()
    if not path.is_relative_to(ROOT) or path.suffix != '.ipynb':
        parser.error('--notebook must identify an .ipynb file inside this repository')
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(notebook, km=manager, timeout=1800,
                            resources={'metadata': {'path': str(ROOT)}}, allow_errors=False)
    client.on_cell_start = lambda cell, cell_index: print(f'Cell {cell_index+1}/{len(notebook.cells)}: {cell.cell_type}', flush=True)
    environment = os.environ.copy()
    environment['IPYTHONDIR'] = str(ROOT/'cache/ipython')
    try:
        client.execute(env=environment)
    finally:
        nbformat.write(notebook, path)
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    nbformat.validate(notebook)
    print('PASS: executed and saved', path.name, flush=True)


if __name__ == '__main__':
    main()
