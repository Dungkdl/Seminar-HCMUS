"""Build the Run 20 full-cohort Kaggle notebook."""
import ast
from pathlib import Path

from package_run4_run5 import ROOT, write_notebook
from package_run15_run16 import visual_config


def package(destination):
    destination.mkdir(parents=True, exist_ok=True)
    tree = ast.parse((ROOT/'_support/research_bank.py').read_text(encoding='utf8'))
    bootstrap = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == 'BOOTSTRAP_CELL' for t in node.targets))
    names = ('run5_xray.py','run6_xray_fusion.py','run10_extra_photo_data.py','run12_photo_adaptation.py',
        'run7_xray_kd.py','run13_balanced_clinical_kd.py','run14_class_aware_kd.py','run15_mil_pooling.py',
        'run20_full_cohort.py')
    helpers = {name: Path(__file__).with_name(name).read_text(encoding='utf8') for name in names}
    body = """
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('Select a CUDA GPU.')
        print('GPU:', torch.cuda.get_device_name(), flush=True)
        source_dir = Path('/kaggle/working/run20_source')
        source_dir.mkdir(exist_ok=True)
        for name, source in HELPER_SOURCES.items():
            (source_dir/name).write_text(source, encoding='utf8', newline='\\n')
        sys.path.insert(0, str(source_dir))
        from run20_full_cohort import run_full_cohort
        summary, contrast = run_full_cohort(RUN7_ROOT, RUN12_ROOT, RUN13_ROOT, PREPARED_ROOT, FEATURE_ROOT,
            PHOTO_ROOTS, IMAGE_ROOT, RESEARCH_ASSETS['models']['student'],
            '/kaggle/working/runs/code_run20_full_cohort_v1', image_batch=IMAGE_BATCH_SIZE)
        display(summary)
        print(json.dumps(contrast, indent=2))
        """
    write_notebook(destination/'Run20_Full_Cohort.ipynb', '# Run 20 - Full photo cohort and optional radiographs',
        visual_config(), bootstrap, body.replace('HELPER_SOURCES', repr(helpers)))


if __name__ == '__main__':
    package(ROOT/'_support/dist/run20')
