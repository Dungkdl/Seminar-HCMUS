"""Build Run 24 Kaggle notebook using the same private inputs as Run 23."""
import ast
from pathlib import Path

from package_run4_run5 import ROOT, write_notebook
from package_run15_run16 import visual_config


def package(destination):
    destination.mkdir(parents=True, exist_ok=True)
    tree = ast.parse((ROOT / '_support/research_bank.py').read_text(encoding='utf-8'))
    bootstrap = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'BOOTSTRAP_CELL' for t in node.targets))
    names = ('run5_xray.py', 'run6_xray_fusion.py', 'run10_extra_photo_data.py', 'run12_photo_adaptation.py',
             'run7_xray_kd.py', 'run13_balanced_clinical_kd.py', 'run14_class_aware_kd.py', 'run15_mil_pooling.py',
             'run20_full_cohort.py', 'run21_data_quality.py', 'run22_multitarget.py', 'run23_specialists.py',
             'run24_partial_positive.py')
    helpers = {name: Path(__file__).with_name(name).read_text(encoding='utf-8') for name in names}
    config = visual_config() + """
        RUN23_ROOT = study_root('run-23-modality-specialists-pro-6000', 'code_run23_specialists_v1', 'completed.json')
        MULTI_ASSET_ROOT = mounted_root('datasets', 'messi1231', 'clindistill-multi-target-train-images-v1', marker='image_index.json')
        """
    body = """
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('Select a CUDA GPU.')
        print('GPU:', torch.cuda.get_device_name(), flush=True)
        source_dir = Path('/kaggle/working/run24_source')
        source_dir.mkdir(exist_ok=True)
        for name, source in HELPER_SOURCES.items():
            (source_dir / name).write_text(source, encoding='utf-8', newline='\\n')
        sys.path.insert(0, str(source_dir))
        from run24_partial_positive import run_partial_positive
        summary, contrast = run_partial_positive(RUN7_ROOT, RUN12_ROOT, RUN13_ROOT, RUN23_ROOT, PREPARED_ROOT,
            FEATURE_ROOT, PHOTO_ROOTS, IMAGE_ROOT, MULTI_ASSET_ROOT, RESEARCH_ASSETS['models']['student'],
            '/kaggle/working/runs/code_run24_partial_positive_v1', image_batch=IMAGE_BATCH_SIZE)
        display(summary)
        print(json.dumps(contrast, indent=2))
        """
    write_notebook(destination / 'Run24_Partial_Positive.ipynb',
                   '# Run 24 - Partial-positive supervision and class-specific evidence',
                   config, bootstrap, body.replace('HELPER_SOURCES', repr(helpers)))


if __name__ == '__main__':
    package(ROOT / '_support/dist/run24')
