"""Execute the notebook cell by cell, saving progress after every cell (usage: python run_nb.py <notebook.ipynb>)."""
import sys, time, nbformat
from nbclient import NotebookClient
path = sys.argv[1]
nb = nbformat.read(path, as_version=4)
T0 = time.time()
def done(cell, cell_index, **kw):
    print(f"[{time.time() - T0:7.0f}s] cell {cell_index + 1}/{len(nb.cells)} {cell.cell_type} done", flush=True)
    nbformat.write(nb, path)
client = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": "."}}, on_cell_executed=done)
client.execute()
nbformat.write(nb, path)
print("NOTEBOOK COMPLETE", flush=True)
