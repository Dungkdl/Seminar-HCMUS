"""Build Run 15 and Run 16 notebooks for independent PRO 6000 experiments."""
import ast
from pathlib import Path

from package_run4_run5 import ROOT, write_notebook


def package(destination):
    tree = ast.parse((ROOT / '_support/research_bank.py').read_text(encoding='utf-8'))
    bootstrap = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'BOOTSTRAP_CELL' for t in node.targets))
    names = ('run5_xray.py', 'run6_xray_fusion.py', 'run10_extra_photo_data.py', 'run12_photo_adaptation.py',
             'run7_xray_kd.py', 'run13_balanced_clinical_kd.py', 'run14_class_aware_kd.py', 'run15_mil_pooling.py',
             'run16_xray_adaptation.py')
    helpers = {name: Path(__file__).with_name(name).read_text(encoding='utf-8') for name in names}
    config = """
        from pathlib import Path
        RESEARCH_BANK_OVERRIDE = '/kaggle/input/notebooks/messi1231/notebook308b8c1b62/clindistill_research_v6'
        FEATURE_ROOT = Path('/kaggle/input/notebooks/messi1231/code-01-features-only-v051/data/COde_processed/research_features_v3')
        PREPARED_ROOT = Path('/kaggle/input/datasets/messi1231/code-v1')
        IMAGE_ROOT = Path('/kaggle/input/datasets/messi1231/radiograph-images')
        PHOTO_ROOTS = [Path('/kaggle/input/datasets/ngoanhkhoa143/code-full-offline-assets-2/code_full_offline_assets/data'),
                       Path('/kaggle/input/datasets/messi1231/clindistill-cohort-images-v1')]
        def study_root(notebook, run, marker):
            path = Path('/kaggle/input/notebooks/messi1231') / notebook / 'runs' / run
            if not (path / marker).is_file():
                candidates = sorted(Path('/kaggle/input').glob(f'**/{run}/{marker}'))
                if len(candidates) != 1:
                    raise FileNotFoundError(f'Attach the completed {notebook} output.')
                path = candidates[0].parent
            print(notebook, path)
            return path
        RUN7_ROOT = study_root('run07-xray-kd-validation', 'code_run7_xray_kd_v1', 'run7_protocol.json')
        RUN12_ROOT = study_root('run-12-photo-encoder-adaptation', 'code_run12_photo_adaptation_v1', 'completed.json')
        RUN13_ROOT = study_root('run-13-balanced-clinical-kd-pro-6000', 'code_run13_balanced_clinical_kd_v1', 'completed.json')
        IMAGE_BATCH_SIZE = 8
        """
    for number, title, module, entry, run_name in (
            (15, 'MIL_Pooling', 'run15_mil_pooling', 'run_pooling', 'code_run15_mil_pooling_v1'),
            (16, 'XRay_Adaptation', 'run16_xray_adaptation', 'run_xray_adaptation', 'code_run16_xray_adaptation_v1')):
        folder = destination / f'run{number}'
        folder.mkdir(parents=True, exist_ok=True)
        body = """
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('Select a CUDA GPU.')
        print('GPU:', torch.cuda.get_device_name(), flush=True)
        source_dir = Path('/kaggle/working/EXPERIMENT_source')
        source_dir.mkdir(exist_ok=True)
        for name, source in HELPER_SOURCES.items():
            (source_dir / name).write_text(source, encoding='utf-8', newline='\\n')
        sys.path.insert(0, str(source_dir))
        from MODULE import ENTRY
        summary, contrast = ENTRY(RUN7_ROOT, RUN12_ROOT, RUN13_ROOT, PREPARED_ROOT, FEATURE_ROOT,
            PHOTO_ROOTS, IMAGE_ROOT, RESEARCH_ASSETS['models']['student'],
            '/kaggle/working/runs/EXPERIMENT', image_batch=IMAGE_BATCH_SIZE)
        display(summary)
        print(json.dumps(contrast, indent=2))
        """
        body = body.replace('EXPERIMENT', run_name).replace('MODULE', module).replace('ENTRY', entry).replace('HELPER_SOURCES', repr(helpers))
        write_notebook(folder / f'Run{number}_{title}.ipynb', f'# Run {number} - {title.replace("_", " ")}', config, bootstrap, body)


if __name__ == '__main__':
    package(ROOT / '_support/dist')
