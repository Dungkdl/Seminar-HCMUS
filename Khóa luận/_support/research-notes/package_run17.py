"""Build the Run 17 global-local Kaggle notebook."""
import ast
from pathlib import Path

from package_run4_run5 import ROOT, write_notebook
from package_run15_run16 import visual_config


def package(destination):
    destination.mkdir(parents=True, exist_ok=True)
    tree = ast.parse((ROOT/'_support/research_bank.py').read_text(encoding='utf8'))
    bootstrap = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'BOOTSTRAP_CELL' for t in node.targets))
    names = ('run5_xray.py', 'run6_xray_fusion.py', 'run10_extra_photo_data.py', 'run12_photo_adaptation.py',
             'run7_xray_kd.py', 'run13_balanced_clinical_kd.py', 'run14_class_aware_kd.py', 'run15_mil_pooling.py',
             'run17_global_local.py')
    helpers = {name: Path(__file__).with_name(name).read_text(encoding='utf8') for name in names}
    config = visual_config() + """
        RUN15_ROOT = study_root('run-15-mil-pooling-pro-6000', 'code_run15_mil_pooling_v1', 'completed.json')
        """
    write_notebook(destination/'Run17_Global_Local.ipynb', '# Run 17 - Whole-image and local crop evidence', config,
        bootstrap, """
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('Select a CUDA GPU.')
        print('GPU:', torch.cuda.get_device_name(), flush=True)
        source_dir = Path('/kaggle/working/run17_source')
        source_dir.mkdir(exist_ok=True)
        for name, source in HELPER_SOURCES.items():
            (source_dir / name).write_text(source, encoding='utf-8', newline='\\n')
        sys.path.insert(0, str(source_dir))
        from run17_global_local import run_global_local
        summary, contrast = run_global_local(RUN7_ROOT, RUN12_ROOT, RUN13_ROOT, RUN15_ROOT, PREPARED_ROOT, FEATURE_ROOT,
            PHOTO_ROOTS, IMAGE_ROOT, RESEARCH_ASSETS['models']['student'],
            '/kaggle/working/runs/code_run17_global_local_v1', image_batch=IMAGE_BATCH_SIZE)
        display(summary)
        print(json.dumps(contrast, indent=2))
        """.replace('HELPER_SOURCES', repr(helpers)))


if __name__ == '__main__':
    package(ROOT/'_support/dist/run17')
