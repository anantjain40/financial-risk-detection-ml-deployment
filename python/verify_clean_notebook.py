"""Execute the clean release notebook in a fresh, explicit project kernel.
No dependency changes; never execute the development archive. Run after stopping services.
"""
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / 'notebooks/financial_risk_detection.ipynb'
REPORT = ROOT / 'output/notebook_qa_report.json'

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def snapshot():
    files = [p for folder in ('data','models','output','experiments','api','python','tests','docs')
             for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts
             and p.suffix != '.pyc' and p != REPORT]
    files += [ROOT/name for name in ('requirements.txt','requirements-lock.txt','requirements-api.txt','Dockerfile','.dockerignore')]
    return {p.relative_to(ROOT).as_posix():digest(p) for p in sorted(files)}

def execute_fresh(notebook, cwd):
    # A temporary kernel spec guarantees use of this interpreter, not a global kernel.
    with tempfile.TemporaryDirectory(prefix='project13-kernel-') as directory:
        kernels = Path(directory)
        kernel = kernels/'project13-release-qa'
        kernel.mkdir()
        (kernel/'kernel.json').write_text(json.dumps({'argv':[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'Project 13 isolated QA','language':'python'}),encoding='utf-8')
        ksm = KernelSpecManager(kernel_dirs=[str(kernels)], ensure_native_kernel=False)
        # Let NotebookClient own the kernel so it also shuts it down after execution.
        client = NotebookClient(notebook, kernel_name='project13-release-qa', kernel_manager_class=KernelManager,
                                timeout=180, resources={'metadata':{'path':str(cwd)}}, allow_errors=False)
        manager = KernelManager(kernel_name='project13-release-qa', kernel_spec_manager=ksm)
        client.km = manager
        client.owns_km = True
        return client.execute()

def main():
    print('===== FRESH KERNEL NOTEBOOK QA =====',flush=True)
    expected = ROOT/'.venv/Scripts/python.exe'
    if sys.platform!='win32' or Path(sys.executable).resolve()!=expected.resolve():
        raise RuntimeError('Use the frozen project .venv interpreter on Windows.')
    notebook = nbformat.read(NOTEBOOK,as_version=4)
    nbformat.validate(notebook)
    if 'read-only release verification' not in notebook.cells[0].source.lower():
        raise RuntimeError('Wrong notebook: install the cleaned release notebook first. Do NOT run the development archive.')
    code_cells = [c for c in notebook.cells if c.cell_type=='code']
    if len(code_cells)!=14 or len(notebook.cells)!=30:
        raise RuntimeError('Unexpected cleaned notebook structure; inspect before running.')
    for cell in code_cells:
        cell.outputs=[]
        cell.execution_count=None
    before = snapshot()
    notebook_hash_before = digest(NOTEBOOK)
    print(f'Protected files: {len(before)} | Executing {len(code_cells)} code cells in fresh kernel',flush=True)
    try:
        executed = execute_fresh(notebook,ROOT)
    except Exception:
        after=snapshot()
        print('Protected files unchanged:',before==after,flush=True)
        print('Original notebook not replaced. Review traceback; do not retrain or alter frozen files.',flush=True)
        raise
    after=snapshot()
    if before!=after:
        changed=sorted(k for k in set(before)|set(after) if before.get(k)!=after.get(k))
        raise RuntimeError(f'Protected project files changed: {changed}. Notebook not replaced.')
    code_cells=[c for c in executed.cells if c.cell_type=='code']
    counts=[c.execution_count for c in code_cells]
    errors=[o for c in code_cells for o in c.outputs if o.output_type=='error']
    streams='\n'.join(o.get('text','') for c in code_cells for o in c.outputs if o.output_type=='stream')
    matches=re.findall(r'NOTEBOOK RELEASE QA: (\d+)/(\d+) PASS',streams)
    if counts!=list(range(1,len(code_cells)+1)) or errors or len(matches)!=1 or matches[0][0]!=matches[0][1]:
        raise RuntimeError('Notebook execution evidence incomplete; original notebook not replaced.')
    qa_passed,qa_total=map(int,matches[0])
    if qa_total!=41 or 'Retraining performed: NO | New held-out predictions: 0 | MLflow runs created: 0' not in streams:
        raise RuntimeError('Missing release QA completion marker.')
    if digest(NOTEBOOK)!=notebook_hash_before:
        raise RuntimeError('Notebook changed on disk while running; close editor and retry.')
    # Preserve original normal kernel metadata instead of the temporary kernel name.
    executed.metadata.kernelspec={'display_name':'.venv (3.13.16)','language':'python','name':'python3'}
    nbformat.validate(executed)
    temporary=NOTEBOOK.with_suffix('.executed.tmp')
    nbformat.write(executed,temporary)
    temporary.replace(NOTEBOOK)
    evidence={'overall_status':'PASS','qa_passed':qa_passed,'qa_total':qa_total,
              'notebook_cells':len(executed.cells),'executed_code_cells':len(code_cells),'execution_counts':counts,
              'error_outputs':len(errors),'protected_files':len(before),'protected_files_unchanged':True,
              'notebook_sha256':digest(NOTEBOOK),'fresh_kernel':True,'python':sys.version.split()[0],
              'retraining_performed':False,'new_test_predictions':0,'new_mlflow_runs':0,
              'scope':'Read-only release replay; historical API/Docker evidence, no live servers required.'}
    REPORT.write_text(json.dumps(evidence,indent=2),encoding='utf-8')
    print(f'Code cells executed: {len(code_cells)}/{len(code_cells)}',flush=True)
    print(f'NOTEBOOK RELEASE QA: {qa_passed}/{qa_total} PASS',flush=True)
    print('Error outputs: 0 | Protected files unchanged: YES',flush=True)
    print('Retraining performed: NO | New held-out predictions: 0 | MLflow runs created: 0',flush=True)
    print('NOTEBOOK REPRODUCIBILITY: PASS',flush=True)
    print('Report:',REPORT,flush=True)

if __name__=='__main__':
    main()
