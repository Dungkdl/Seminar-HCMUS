"""Build the standalone Run 13 Kaggle notebook."""
import ast
from pathlib import Path

from package_run4_run5 import ROOT, write_notebook


def package(destination):
    destination.mkdir(parents=True, exist_ok=True)
    tree = ast.parse((ROOT / '_support/research_bank.py').read_text(encoding='utf-8'))
    bootstrap = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'BOOTSTRAP_CELL' for t in node.targets))
    names = ('run5_xray.py', 'run6_xray_fusion.py', 'run10_extra_photo_data.py', 'run12_photo_adaptation.py', 'run7_xray_kd.py', 'run13_balanced_clinical_kd.py')
    helpers = {name: Path(__file__).with_name(name).read_text(encoding='utf-8') for name in names}
    write_notebook(destination / 'Run13_Balanced_Clinical_KD.ipynb',
        '# Run 13 — Balanced clinical distillation\n\nAdapted Student, independent OOF Teachers and published Balanced KD.',
        """
        from pathlib import Path
        RESEARCH_BANK_OVERRIDE = '/kaggle/input/notebooks/messi1231/notebook308b8c1b62/clindistill_research_v6'
        FEATURE_ROOT = Path('/kaggle/input/notebooks/messi1231/code-01-features-only-v051/data/COde_processed/research_features_v3')
        PREPARED_ROOT = Path('/kaggle/input/datasets/messi1231/code-v1')
        IMAGE_ROOT = Path('/kaggle/input/datasets/messi1231/radiograph-images')
        RUN7_ROOT = Path('/kaggle/input/notebooks/messi1231/run07-xray-kd-validation/runs/code_run7_xray_kd_v1')
        PHOTO_ROOTS = [Path('/kaggle/input/datasets/ngoanhkhoa143/code-full-offline-assets-2/code_full_offline_assets/data'),
                       Path('/kaggle/input/datasets/messi1231/clindistill-cohort-images-v1')]
        RUN12_ROOT = Path('/kaggle/input/notebooks/messi1231/run-12-photo-encoder-adaptation/runs/code_run12_photo_adaptation_v1')
        if not (RUN12_ROOT / 'completed.json').is_file():
            candidates = sorted(Path('/kaggle/input').glob('**/code_run12_photo_adaptation_v1/completed.json'))
            if len(candidates) != 1:
                raise FileNotFoundError('Attach completed Run 12 Notebook Output.')
            RUN12_ROOT = candidates[0].parent
        print('Run 12 output:', RUN12_ROOT)
        IMAGE_BATCH_SIZE = 8
        if not (RUN7_ROOT / 'run7_protocol.json').is_file():
            candidates = sorted(Path('/kaggle/input').glob('**/code_run7_xray_kd_v1/run7_protocol.json'))
            if len(candidates) != 1:
                raise FileNotFoundError('Attach the Run 7 Notebook Output and set RUN7_ROOT to the folder containing run7_protocol.json.')
            RUN7_ROOT = candidates[0].parent
        print('Run 7 output:', RUN7_ROOT)
        """, bootstrap, """
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError('Select a CUDA GPU for Run 13.')
        source_dir = Path('/kaggle/working/run13_source')
        source_dir.mkdir(exist_ok=True)
        for name, source in HELPER_SOURCES.items():
            (source_dir / name).write_text(source, encoding='utf-8', newline='\\n')
        sys.path.insert(0, str(source_dir))
        from run13_balanced_clinical_kd import run_clinical_kd

        summary, contrast = run_clinical_kd(RUN7_ROOT, RUN12_ROOT, PREPARED_ROOT, FEATURE_ROOT, PHOTO_ROOTS, IMAGE_ROOT,
            RESEARCH_ASSETS['models']['student'], '/kaggle/working/runs/code_run13_balanced_clinical_kd_v1',
            image_batch=IMAGE_BATCH_SIZE)
        display(summary)
        print(json.dumps(contrast, indent=2))
        """.replace('HELPER_SOURCES', repr(helpers)))


if __name__ == '__main__':
    package(ROOT / '_support/dist/run13')
