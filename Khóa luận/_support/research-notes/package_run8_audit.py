"""Build the checkpoint audit notebook from the unchanged Run 7 training sources."""
import ast
from pathlib import Path

from package_run4_run5 import ROOT, write_notebook


def package(destination):
    destination.mkdir(parents=True, exist_ok=True)
    tree = ast.parse((ROOT / '_support/research_bank.py').read_text(encoding='utf-8'))
    bootstrap = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'BOOTSTRAP_CELL' for t in node.targets))
    names = ('run5_xray.py', 'run6_xray_fusion.py', 'run7_xray_kd.py', 'run8_checkpoint_audit.py')
    helpers = {name: Path(__file__).with_name(name).read_text(encoding='utf-8') for name in names}
    write_notebook(destination / 'Run08_Run7_Checkpoint_Audit.ipynb',
        '# Run 8 — Run 7 checkpoint audit\n\nCompare frozen Students on validation before changing the architecture.',
        """
        from pathlib import Path
        RESEARCH_BANK_OVERRIDE = '/kaggle/input/notebooks/messi1231/notebook308b8c1b62/clindistill_research_v6'
        FEATURE_ROOT = Path('/kaggle/input/notebooks/messi1231/code-01-features-only-v051/data/COde_processed/research_features_v3')
        PREPARED_ROOT = Path('/kaggle/input/datasets/messi1231/code-v1')
        IMAGE_ROOT = Path('/kaggle/input/datasets/messi1231/radiograph-images')
        RUN7_ROOT = Path('/kaggle/input/notebooks/messi1231/run07-xray-kd-validation/runs/code_run7_xray_kd_v1')
        if not (RUN7_ROOT / 'run7_protocol.json').is_file():
            candidates = sorted(Path('/kaggle/input').glob('**/code_run7_xray_kd_v1/run7_protocol.json'))
            if len(candidates) != 1:
                raise FileNotFoundError('Attach the completed Run 7 Notebook Output and set RUN7_ROOT to the folder containing run7_protocol.json.')
            RUN7_ROOT = candidates[0].parent
        print('Run 7 output:', RUN7_ROOT)
        """, bootstrap, """
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError('Select the GPU to reconstruct the frozen X-ray descriptors.')
        source_dir = Path('/kaggle/working/run8_source')
        source_dir.mkdir(exist_ok=True)
        for name, source in HELPER_SOURCES.items():
            (source_dir / name).write_text(source, encoding='utf-8', newline='\\n')
        sys.path.insert(0, str(source_dir))
        from run8_checkpoint_audit import audit

        summary, per_class = audit(RUN7_ROOT, PREPARED_ROOT, FEATURE_ROOT, IMAGE_ROOT,
            RESEARCH_ASSETS['models']['student'], '/kaggle/working/runs/code_run8_checkpoint_audit_v1')
        display(summary)
        display(per_class[per_class['class'] == 'Tooth Structure Loss'])
        """.replace('HELPER_SOURCES', repr(helpers)))


if __name__ == '__main__':
    package(ROOT / '_support/dist/run8')
