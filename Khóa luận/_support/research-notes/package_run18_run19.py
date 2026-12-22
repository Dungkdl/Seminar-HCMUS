"""Build independent Run 18 and Run 19 Kaggle notebooks."""
import ast
from pathlib import Path
import sys

from package_run4_run5 import ROOT, write_notebook
from package_run15_run16 import visual_config


EXPERIMENTS = {
    18: ('Dual_Representation','run18_dual_representation','run_dual_representation','code_run18_dual_representation_v1'),
    19: ('Joint_Fine_Tuning','run19_joint_fine_tuning','run_joint_fine_tuning','code_run19_joint_fine_tuning_v1'),
}


def package(number, destination):
    title,module,entry,run_name = EXPERIMENTS[number]
    destination.mkdir(parents=True,exist_ok=True)
    tree=ast.parse((ROOT/'_support/research_bank.py').read_text(encoding='utf8'))
    bootstrap=next(ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign)
                   and any(isinstance(t,ast.Name) and t.id=='BOOTSTRAP_CELL' for t in node.targets))
    names=['run5_xray.py','run6_xray_fusion.py','run10_extra_photo_data.py','run12_photo_adaptation.py',
           'run7_xray_kd.py','run13_balanced_clinical_kd.py','run14_class_aware_kd.py','run15_mil_pooling.py',
           'run16_xray_adaptation.py','run18_dual_representation.py']
    if number==19:
        names.append('run19_joint_fine_tuning.py')
    helpers={name:Path(__file__).with_name(name).read_text(encoding='utf8') for name in names}
    config=visual_config()+"""
        RUN16_ROOT = study_root('run-16-xray-adaptation-pro-6000', 'code_run16_xray_adaptation_v1', 'completed.json')
        """
    body="""
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('Select a CUDA GPU.')
        print('GPU:',torch.cuda.get_device_name(),flush=True)
        source_dir=Path('/kaggle/working/EXPERIMENT_source')
        source_dir.mkdir(exist_ok=True)
        for name,source in HELPER_SOURCES.items():
            (source_dir/name).write_text(source,encoding='utf8',newline='\\n')
        sys.path.insert(0,str(source_dir))
        from MODULE import ENTRY
        summary,contrast=ENTRY(RUN7_ROOT,RUN12_ROOT,RUN13_ROOT,RUN16_ROOT,PREPARED_ROOT,FEATURE_ROOT,
            PHOTO_ROOTS,IMAGE_ROOT,RESEARCH_ASSETS['models']['student'],
            '/kaggle/working/runs/EXPERIMENT',image_batch=IMAGE_BATCH_SIZE)
        display(summary)
        print(json.dumps(contrast,indent=2))
        """
    body=body.replace('EXPERIMENT',run_name).replace('MODULE',module).replace('ENTRY',entry).replace('HELPER_SOURCES',repr(helpers))
    write_notebook(destination/f'Run{number}_{title}.ipynb',f'# Run {number} - {title.replace("_"," ")}',config,bootstrap,body)


if __name__=='__main__':
    for number in map(int,sys.argv[1:] or EXPERIMENTS):
        package(number,ROOT/f'_support/dist/run{number}')
