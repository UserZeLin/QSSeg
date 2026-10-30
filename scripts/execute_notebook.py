"""Execute and save all real Jupyter outputs, using a chosen local Python."""
from pathlib import Path
import argparse
import json
import os
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--python', default=sys.executable, help='Python executable containing ipykernel and inference dependencies')
    parser.add_argument('--notebook', default='notebooks/01_end_to_end_demo.ipynb',
                        help='Repository-relative notebook path (Chinese or English walkthrough)')
    parser.add_argument('--in-process',action='store_true',help='Execute trusted local cells with IPython in this process; no kernel sockets or connection files')
    args = parser.parse_args()
    if args.in_process:
        execute_in_process(args.notebook)
        return
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client import KernelManager
    from jupyter_client.kernelspec import KernelSpecManager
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


def execute_in_process(relative):
    """A local fallback for managed Windows environments that forbid kernel ACLs."""
    path=(ROOT/relative).resolve()
    if not path.is_relative_to(ROOT) or path.suffix!='.ipynb':raise ValueError('Notebook must be inside repository')
    os.environ['IPYTHONDIR']=str(ROOT/'cache/ipython')
    import matplotlib
    matplotlib.use('Agg',force=True)
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    from traitlets.config import Config
    cfg=Config();cfg.HistoryManager.hist_file=':memory:'
    shell=InteractiveShell.instance(config=cfg)
    book=json.loads(path.read_text(encoding='utf-8'));previous=Path.cwd();os.chdir(ROOT)
    try:
        for i,cell in enumerate(book['cells']):
            if cell['cell_type']!='code':continue
            source=''.join(cell['source']);print(f'Cell {i+1}/{len(book["cells"])}',flush=True)
            with capture_output() as captured:result=shell.run_cell(source,store_history=True)
            outputs=[]
            for stream,value in [('stdout',captured.stdout),('stderr',captured.stderr)]:
                if value:outputs.append(dict(output_type='stream',name=stream,text=value))
            for output in captured.outputs:outputs.append(dict(output_type='display_data',data=output.data,metadata=output.metadata))
            cell['outputs']=outputs;cell['execution_count']=result.execution_count
            error=result.error_before_exec or result.error_in_exec
            if error:raise error
    finally:
        path.write_text(json.dumps(book,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
        os.chdir(previous)
    print('PASS: executed and saved',path.name,'(in-process IPython)',flush=True)


if __name__ == '__main__':
    main()
