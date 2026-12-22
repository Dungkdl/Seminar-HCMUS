"""Synthetic paired Run 5 exercises the real fit/report path with a stub encoder."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from clindistill.artifacts import file_hash, read_json, write_json
from test_research_pipeline import PROJECT, config, synthetic_features

spec = importlib.util.spec_from_file_location('run5', PROJECT / '_support/research-notes/run5_xray.py')
run5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run5)
spec6 = importlib.util.spec_from_file_location('run6', PROJECT / '_support/research-notes/run6_xray_fusion.py')
run6 = importlib.util.module_from_spec(spec6)
with patch.dict(sys.modules, {'run5_xray': run5}):
    spec6.loader.exec_module(run6)
spec7 = importlib.util.spec_from_file_location('run7', PROJECT / '_support/research-notes/run7_xray_kd.py')
run7 = importlib.util.module_from_spec(spec7)
with patch.dict(sys.modules, {'run6_xray_fusion': run6}):
    spec7.loader.exec_module(run7)
spec8 = importlib.util.spec_from_file_location('run8', PROJECT / '_support/research-notes/run8_checkpoint_audit.py')
run8 = importlib.util.module_from_spec(spec8)
with patch.dict(sys.modules, {'run6_xray_fusion': run6, 'run7_xray_kd': run7}):
    spec8.loader.exec_module(run8)
spec9 = importlib.util.spec_from_file_location('run9', PROJECT / '_support/research-notes/run9_xray_resolution.py')
run9 = importlib.util.module_from_spec(spec9)
with patch.dict(sys.modules, {'run6_xray_fusion': run6}):
    spec9.loader.exec_module(run9)
spec10 = importlib.util.spec_from_file_location('run10', PROJECT / '_support/research-notes/run10_extra_photo_data.py')
run10 = importlib.util.module_from_spec(spec10)
with patch.dict(sys.modules, {'run6_xray_fusion': run6}):
    spec10.loader.exec_module(run10)
spec11 = importlib.util.spec_from_file_location('run11', PROJECT / '_support/research-notes/run11_joint_photo_balanced.py')
run11 = importlib.util.module_from_spec(spec11)
with patch.dict(sys.modules, {'run6_xray_fusion': run6, 'run10_extra_photo_data': run10}):
    spec11.loader.exec_module(run11)
spec12 = importlib.util.spec_from_file_location('run12', PROJECT / '_support/research-notes/run12_photo_adaptation.py')
run12 = importlib.util.module_from_spec(spec12)
with patch.dict(sys.modules, {'run5_xray': run5, 'run6_xray_fusion': run6, 'run10_extra_photo_data': run10}):
    spec12.loader.exec_module(run12)
spec13 = importlib.util.spec_from_file_location('run13', PROJECT / '_support/research-notes/run13_balanced_clinical_kd.py')
run13 = importlib.util.module_from_spec(spec13)
with patch.dict(sys.modules, {'run5_xray': run5, 'run6_xray_fusion': run6, 'run7_xray_kd': run7,
                             'run10_extra_photo_data': run10, 'run12_photo_adaptation': run12}):
    spec13.loader.exec_module(run13)


spec14 = importlib.util.spec_from_file_location('run14', PROJECT / '_support/research-notes/run14_class_aware_kd.py')
run14 = importlib.util.module_from_spec(spec14)
with patch.dict(sys.modules, {'run5_xray': run5, 'run6_xray_fusion': run6, 'run10_extra_photo_data': run10,
                             'run12_photo_adaptation': run12, 'run13_balanced_clinical_kd': run13}):
    spec14.loader.exec_module(run14)


spec15 = importlib.util.spec_from_file_location('run15', PROJECT / '_support/research-notes/run15_mil_pooling.py')
run15 = importlib.util.module_from_spec(spec15)
with patch.dict(sys.modules, {'run5_xray': run5, 'run6_xray_fusion': run6, 'run10_extra_photo_data': run10,
                             'run12_photo_adaptation': run12, 'run13_balanced_clinical_kd': run13,
                             'run14_class_aware_kd': run14}):
    spec15.loader.exec_module(run15)
spec16 = importlib.util.spec_from_file_location('run16', PROJECT / '_support/research-notes/run16_xray_adaptation.py')
run16 = importlib.util.module_from_spec(spec16)
with patch.dict(sys.modules, {'run5_xray': run5, 'run6_xray_fusion': run6, 'run12_photo_adaptation': run12,
                             'run15_mil_pooling': run15}):
    spec16.loader.exec_module(run16)


spec17 = importlib.util.spec_from_file_location('run17', PROJECT / '_support/research-notes/run17_global_local.py')
run17 = importlib.util.module_from_spec(spec17)
with patch.dict(sys.modules, {'run5_xray': run5, 'run6_xray_fusion': run6, 'run12_photo_adaptation': run12,
                             'run15_mil_pooling': run15}):
    spec17.loader.exec_module(run17)


spec18 = importlib.util.spec_from_file_location('run18', PROJECT / '_support/research-notes/run18_dual_representation.py')
run18 = importlib.util.module_from_spec(spec18)
with patch.dict(sys.modules, {'run6_xray_fusion': run6, 'run12_photo_adaptation': run12,
                             'run13_balanced_clinical_kd': run13, 'run15_mil_pooling': run15,
                             'run16_xray_adaptation': run16}):
    spec18.loader.exec_module(run18)


spec19 = importlib.util.spec_from_file_location('run19', PROJECT / '_support/research-notes/run19_joint_fine_tuning.py')
run19 = importlib.util.module_from_spec(spec19)
with patch.dict(sys.modules, {'run5_xray': run5, 'run12_photo_adaptation': run12,
                             'run13_balanced_clinical_kd': run13, 'run15_mil_pooling': run15,
                             'run18_dual_representation': run18}):
    spec19.loader.exec_module(run19)


spec20 = importlib.util.spec_from_file_location('run20', PROJECT / '_support/research-notes/run20_full_cohort.py')
run20 = importlib.util.module_from_spec(spec20)
with patch.dict(sys.modules, {'run5_xray': run5, 'run12_photo_adaptation': run12,
                             'run13_balanced_clinical_kd': run13, 'run14_class_aware_kd': run14,
                             'run15_mil_pooling': run15}):
    spec20.loader.exec_module(run20)


spec21 = importlib.util.spec_from_file_location('run21', PROJECT / '_support/research-notes/run21_data_quality.py')
run21 = importlib.util.module_from_spec(spec21)
with patch.dict(sys.modules, {'run7_xray_kd': run7, 'run12_photo_adaptation': run12,
                             'run13_balanced_clinical_kd': run13, 'run14_class_aware_kd': run14,
                             'run15_mil_pooling': run15, 'run20_full_cohort': run20}):
    spec21.loader.exec_module(run21)


spec22 = importlib.util.spec_from_file_location('run22', PROJECT / '_support/research-notes/run22_multitarget.py')
run22 = importlib.util.module_from_spec(spec22)
with patch.dict(sys.modules, {'run5_xray':run5,'run12_photo_adaptation':run12,
                             'run13_balanced_clinical_kd':run13,'run14_class_aware_kd':run14,
                             'run15_mil_pooling':run15,'run20_full_cohort':run20}):
    spec22.loader.exec_module(run22)


spec23=importlib.util.spec_from_file_location('run23',PROJECT/'_support/research-notes/run23_specialists.py')
run23=importlib.util.module_from_spec(spec23)
with patch.dict(sys.modules,{'run5_xray':run5,'run6_xray_fusion':run6,'run12_photo_adaptation':run12,
    'run13_balanced_clinical_kd':run13,'run14_class_aware_kd':run14,'run15_mil_pooling':run15,
    'run20_full_cohort':run20,'run21_data_quality':run21,'run22_multitarget':run22}):
    spec23.loader.exec_module(run23)


class Run5Tests(unittest.TestCase):
    def test_run12_real_dino_forward_and_partial_adaptation(self):
        from types import SimpleNamespace
        from transformers import DINOv3ViTConfig, DINOv3ViTModel
        torch.set_num_threads(1)
        torch.manual_seed(1)
        encoder_config = DINOv3ViTConfig(image_size=32, patch_size=16, hidden_size=32,
            intermediate_size=64, num_attention_heads=4, num_hidden_layers=3, num_register_tokens=2)
        photos = SimpleNamespace(metadata={'dimensions': {'student': 64}, 'class_names': ['A', 'B']})
        dataset = [(torch.randn(i % 2 + 1, 3, 32, 32), i % 2) for i in range(4)]
        cfg = config()
        with tempfile.TemporaryDirectory() as tmp:
            for adapted in (False, True):
                encoder = DINOv3ViTModel(encoder_config)
                before = {k: v.clone() for k, v in encoder.state_dict().items()}
                path = Path(tmp) / str(adapted)
                state, sha = run12.photo_pretrain(encoder, photos, dataset, path, cfg, 2026, adapted,
                    torch.device('cpu'), torch.float16, 'fixture')
                after = encoder.state_dict()
                changed = {k for k in before if not torch.equal(before[k], after[k])}
                if adapted:
                    self.assertTrue(changed)
                    self.assertTrue(all(k.startswith(('layer.1.', 'layer.2.', 'norm.')) for k in changed))
                else:
                    self.assertFalse(changed)
                self.assertEqual(read_json(path/'completed.json')['visits_seen'], 8)
                resume = DINOv3ViTModel(encoder_config)
                resume.load_state_dict(before)
                _, sha2 = run12.photo_pretrain(resume, photos, dataset, path, cfg, 2026, adapted,
                    torch.device('cpu'), torch.float16, 'fixture')
                self.assertEqual(sha2, sha)
                for k, v in after.items():
                    torch.testing.assert_close(resume.state_dict()[k], v)

    def test_paired_cohort_joint_fit_resume_and_report(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            encoder = root / 'encoder'
            encoder.mkdir()
            (encoder / 'config.json').write_text('{}', encoding='utf-8')
            cache = synthetic_features(root / 'cache', encoders={'student': encoder})
            manifest = read_json(cache / 'feature_manifest.json')
            manifest['debug'] = False
            write_json(cache / 'feature_manifest.json', manifest)
            prepared = root / 'prepared'
            prepared.mkdir()
            files = {}
            from PIL import Image
            folder = root / 'Images/Radiographs'
            folder.mkdir(parents=True)
            for split in run5.SPLITS:
                rows = []
                with np.load(cache / f'{split}.npz', allow_pickle=False) as shard:
                    for i, case in enumerate(shard['ids']):
                        label = int(shard['labels'][i])
                        path = folder / f'{case}.jpg'
                        Image.new('RGB', (16, 16), (len(rows)*7, 20 if split == 'train' else 150, 42)).save(path)
                        rows.append({'case_id': str(case), 'patient_id': str(shard['patients'][i]),
                            'split_group': str(shard['groups'][i]), 'split': split,
                            'bag_signature': str(case), 'eligible_single': True, 'target_labels': [['A','B'][label]], 'labels_multihot': [1-label,label],
                            'single_label_index': label, 'photo_paths': shard['image_paths'][2*i:2*i+2].tolist(),
                            'radiograph_paths': [path.relative_to(root).as_posix()] if i != 0 else []})
                dest = prepared / f'student_single_{split}.jsonl'
                dest.write_text(''.join(json.dumps(row)+'\n' for row in rows), encoding='utf-8')
                files[dest.name] = file_hash(dest)
            # A train-only synthetic text context for the grouped OOF audit.
            source_rows = list(map(json.loads,(prepared/'student_single_train.jsonl').read_text(encoding='utf8').splitlines()))
            context_path = prepared/'teacher_context_train.jsonl'
            context_path.write_text(''.join(json.dumps({'case_id':r['case_id'],'patient_id':r['patient_id'],
                'split':'train','age_raw':'36','gender_raw':'female',
                'clinical_raw_allowlist':{'chief_complaint':'pressure ache' if r['single_label_index']==0 else 'loose fragment'}})+'\n'
                for r in source_rows),encoding='utf8')
            files[context_path.name] = file_hash(context_path)
            # One extra multi-target train visit, with real local synthetic image bytes.
            extra_root=root/'multi_assets'
            extra_names=['Images/Photographs/extra.jpg','Images/Radiographs/extra.jpg']
            for name in extra_names:
                path=extra_root/'multi_target_images'/name
                path.parent.mkdir(parents=True,exist_ok=True)
                Image.new('RGB',(32,32),(120,80,45)).save(path)
            extra_row={'case_id':'extra','patient_id':'extra','split_group':'extra','split':'train',
                'bag_signature':'extra','photo_paths':[extra_names[0]],'radiograph_paths':[extra_names[1]],
                'target_labels':['A','B'],'labels_multihot':[1,1],'single_label_index':None}
            multi_path=prepared/'student_multilabel_candidate_train.jsonl'
            multi_path.write_text(json.dumps(extra_row)+'\n',encoding='utf8')
            files[multi_path.name]=file_hash(multi_path)
            write_json(extra_root/'image_index.json',{'release_id':manifest['request']['release_id'],
                'images':{name:file_hash(extra_root/'multi_target_images'/name) for name in extra_names}})
            # Missing test file is intentional; this experiment must never open it.
            files['student_single_test.jsonl'] = 'unopened-synthetic-test'
            write_json(prepared / 'release.json', {'schema_version':1, 'dataset':'COde',
                'release_id':manifest['request']['release_id'], 'class_names':['A','B'],
                'pending_reviews':['fixture'], 'file_checksums':files})
            cfg = config()
            cfg.update(epochs=1, patience=1, seeds=[2026,2027], debug=False)
            out = root/'study'
            def encode(paths, *args, **kwargs):
                return np.ones((len(paths), 64), dtype=np.float16)
            with patch.object(run5, 'encode_images', side_effect=encode):
                summary, contrast = run5.run_xray(prepared, cache, root, encoder, out, cfg)
                self.assertEqual(set(summary.index), set(run5.ARMS))
                self.assertEqual(contrast['fitted_seeds'], 2)
                self.assertEqual(read_json(out/'paired_cohort.json')['validation']['visits'], 7)
                self.assertEqual(read_json(out/'completed.json')['fits'], 4)
                self.assertFalse(read_json(out/'run5_protocol.json')['test_opened'])
                best = out/'photo_mean/seed_2026/best.pt'
                checksum = file_hash(best)
                run5.run_xray(prepared, cache, root, encoder, out, cfg)
                self.assertEqual(file_hash(best), checksum)
                with self.assertRaisesRegex(ValueError, 'protocol changed'):
                    run5.run_xray(prepared, cache, root, encoder, out, {**cfg, 'epochs':2})

            fusion = root / 'fusion'
            with patch.object(run6, 'encode_images', side_effect=encode):
                summary, contrasts = run6.run_fusion(prepared, cache, root, encoder, fusion, cfg)
                self.assertEqual(set(summary.index), set(run6.ARMS))
                self.assertEqual(len(contrasts), 2)
                self.assertEqual(read_json(fusion/'completed.json')['fits'], 6)
                self.assertFalse(read_json(fusion/'run6_protocol.json')['test_opened'])
                self.assertEqual(read_json(fusion/'paired_cohort.json'), read_json(out/'paired_cohort.json'))
                # The reproduced early arm should match Run 5 under the same frozen inputs.
                early = read_json(fusion/'metrics.json')['run5_early_fusion/2026']
                self.assertEqual(early, read_json(out/'metrics.json')['photo_xray_mean/2026'])
                checkpoint = fusion/'two_branch_photo_xray/seed_2026/best.pt'
                before = file_hash(checkpoint)
                run6.run_fusion(prepared, cache, root, encoder, fusion, cfg)
                self.assertEqual(file_hash(checkpoint), before)

            kd = root / 'kd'
            with patch.object(run6, 'encode_images', side_effect=encode):
                summary, contrasts = run7.run_kd(prepared, cache, root, encoder, kd, cfg)
                self.assertEqual(set(summary.index), set(run7.LOSSES))
                self.assertEqual(len(contrasts), 3)
                self.assertEqual(read_json(kd/'completed.json')['total_fits'], 12)
                self.assertFalse(read_json(kd/'run7_protocol.json')['test_opened'])
                self.assertEqual(read_json(kd/'paired_cohort.json'), read_json(fusion/'paired_cohort.json'))
                self.assertEqual(read_json(kd/'metrics.json')['ce/2026'],
                                 read_json(fusion/'metrics.json')['two_branch_photo_xray/2026'])
                targets = kd/'_oof/seed_2026/targets.npz'
                with np.load(targets, allow_pickle=False) as data:
                    self.assertEqual(len(set(data['ids'])), 23)
                    self.assertEqual(set(data['fold']), {0, 1})
                    self.assertTrue(np.isfinite(data['logits']).all())
                saved = file_hash(targets)
                run7.run_kd(prepared, cache, root, encoder, kd, cfg)
                self.assertEqual(file_hash(targets), saved)
                audit = root / 'audit'
                checkpoints = {p: file_hash(p) for p in kd.glob('*/seed_*/best.pt')}
                with patch.object(run6, 'fit_branches', side_effect=AssertionError('Audit must not train')):
                    summary, diagnostics = run8.audit(kd, prepared, cache, root, encoder, audit)
                self.assertEqual(set(summary.index.get_level_values('rule')), {'original', 'adjusted'})
                self.assertEqual(len(diagnostics), 24)
                self.assertTrue(diagnostics['average_precision'].between(0, 1).all())
                self.assertTrue(read_json(audit/'completed.json')['original_confusion_matrices_reproduced'])
                self.assertEqual({p: file_hash(p) for p in checkpoints}, checkpoints)
                resolution = root / 'resolution'
                with patch.object(run9, 'encode_images', side_effect=encode) as high_encoder:
                    _, comparison = run9.run_resolution(kd, prepared, cache, root, encoder, resolution)
                self.assertEqual(high_encoder.call_args.args[4], 448)
                self.assertEqual(comparison['delta_macro_f1_b_minus_a'], 0.)
                self.assertEqual(read_json(resolution/'completed.json')['fits'], 4)
                self.assertFalse(read_json(resolution/'completed.json')['test_opened'])
                transfer = root / 'photo_transfer'
                with patch.object(run10, 'PRETRAIN_PAIRED_EPOCHS', 1):
                    _, comparison = run10.run_extra_photos(kd, prepared, cache, root, encoder, transfer)
                self.assertIn('all_photo_init_minus_paired_photo_init', comparison)
                complete = read_json(transfer/'completed.json')
                self.assertEqual((complete['student_fits'], complete['photo_fits']), (6, 4))
                self.assertFalse(complete['test_opened'])
                cohorts = read_json(transfer/'photo_pretrain_cohorts.json')
                self.assertEqual([s['cases'] for s in cohorts['cohorts'].values()], [23, 24])
                for arm in cohorts['cohorts']:
                    stats = read_json(transfer/arm/'seed_2026/photo_initialization/completed.json')
                    self.assertEqual(sum(stats['examples_seen_by_class'].values()),
                                     cohorts['steps_per_fit'] * cohorts['batch_size'])
                joint = root / 'joint_photo'
                summary, comparison = run11.run_joint(kd, prepared, cache, root, encoder, joint)
                self.assertEqual(set(summary.index), set(run11.ARMS))
                self.assertIn('aux_all_balanced_minus_aux_paired_balanced', comparison)
                self.assertEqual(read_json(joint/'completed.json')['fits'], 12)
                self.assertFalse(read_json(joint/'completed.json')['test_opened'])
                baseline = read_json(joint/'metrics.json')['paired_ce/2026']
                self.assertEqual(baseline['confusion_matrix'], read_json(kd/'metrics.json')['ce/2026']['confusion_matrix'])
                offset = run11.class_offset(np.array([0, 0, 0, 1]), 2, True, 'cpu')
                torch.testing.assert_close(offset, torch.tensor([np.log(.75), np.log(.25)], dtype=torch.float32))

                from transformers import DINOv3ViTConfig, DINOv3ViTModel
                from clindistill.artifacts import object_hash
                fine = root / 'adaptation'
                (fine/'_inputs').mkdir(parents=True)
                previous = read_json(kd/'run7_protocol.json')
                previous['config']['run_name'] = 'code_run12_photo_adaptation_v1'
                previous['run12_sha256'] = file_hash(Path(run12.__file__))
                previous['run7_protocol_sha256'] = file_hash(kd/'run7_protocol.json')
                write_json(fine/'_inputs/run7_protocol.json', previous)
                write_json(fine/'completed.json', {'fits': 4, 'test_opened': False})
                write_json(fine/'metrics.json', {f'adapted_photo/{seed}': read_json(kd/'metrics.json')[f'ce/{seed}']
                                               for seed in cfg['seeds']})
                # Only the raw-photo extraction is mocked; all Teacher and Student losses fit normally.
                for seed in cfg['seeds']:
                    path = fine/'adapted_photo'/f'seed_{seed}'/'photo_pretrain'
                    path.mkdir(parents=True)
                    photo = run6.TwoBranchMean(64, cfg['feature_dim'], cfg['dropout'], 2, use_xray=True).photo
                    torch.save({'encoder': {'norm.weight': torch.ones(32)}, 'photo': photo.state_dict()}, path/'photo.pt')
                    write_json(path/'completed.json', {'checkpoint_sha256': file_hash(path/'photo.pt'),
                        'identity': object_hash([previous, 'adapted_photo', seed]), 'trainable_encoder_parameters': 32})
                tiny_cfg = DINOv3ViTConfig(image_size=32, hidden_size=32, intermediate_size=64,
                    num_hidden_layers=3, num_attention_heads=4)
                processor_reader = run13.read_json
                with patch.object(run13, 'read_json', side_effect=lambda p: {} if Path(p).name == 'preprocessor_config.json' else processor_reader(p)), \
                     patch.object(run13, 'paired_sources', return_value={}), \
                     patch.object(run13, 'paired_photo_features', side_effect=lambda model, photos, *args: photos), \
                     patch('transformers.AutoModel.from_pretrained', side_effect=lambda *args, **kwargs: DINOv3ViTModel(tiny_cfg)):
                    summary, comparison = run13.run_clinical_kd(kd, fine, prepared, cache, [], root, encoder, root/'clinical_kd')
                self.assertEqual(set(summary.index), set(run13.ARMS))
                self.assertIn('balanced_kd_minus_multimodal_kd', comparison)
                self.assertEqual(read_json(root/'clinical_kd/completed.json')['student_fits'], 14)
                # Reuse the synthetic Run 13 OOF bundles; real MIL fits and raw X-ray adaptation.
                read = run15.read_json
                prepare_study = run15.prepare_visual_study
                def small_study(*args, **kwargs):
                    study = prepare_study(*args, **kwargs)
                    study.size = 32
                    # Synthetic importlib modules cannot be spawned by Windows CUDA DataLoader workers.
                    study.device = torch.device("cpu")
                    study.precision = torch.float16
                    return study
                with patch.object(run15, 'read_json', side_effect=lambda p:
                     {'image_mean': [.5]*3, 'image_std': [.5]*3} if Path(p).name == 'preprocessor_config.json' else read(p)), \
                     patch.object(run15, 'paired_sources', return_value={}), \
                     patch.object(run15, 'paired_photo_features', side_effect=lambda model, photos, *args: photos), \
                     patch.object(run16, 'prepare_visual_study', side_effect=small_study), \
                     patch('transformers.AutoModel.from_pretrained', side_effect=lambda *args, **kwargs: DINOv3ViTModel(tiny_cfg)):
                    mil_summary, _ = run15.run_pooling(kd, fine, root/'clinical_kd', prepared, cache, [], root, encoder, root/'mil')
                    xray_summary, _ = run16.run_xray_adaptation(kd, fine, root/'clinical_kd', prepared, cache, [], root, encoder, root/'xray_adapt')
                self.assertEqual(set(mil_summary.index), set(run15.ARMS))
                self.assertEqual(set(xray_summary.index), set(run16.ARMS))
                self.assertEqual(read_json(root/'mil/completed.json')['student_fits'], 16)
                self.assertEqual(read_json(root/'xray_adapt/completed.json')['xray_pretrain_fits'], 4)
                # Raw photo extraction remains mocked; run all regional Student variants.
                def mock_sources(photos, records, *args):
                    return {name: None for visits in records.values() for row in visits for name in row['photo_paths']}
                def mock_regions(encoder, names, sources, study):
                    return {name: np.full((run17.REGIONS, 64), .1, dtype=np.float16) for name in names}
                with patch.object(run15, 'read_json', side_effect=lambda p:
                     {'image_mean': [.5]*3, 'image_std': [.5]*3} if Path(p).name == 'preprocessor_config.json' else read(p)), \
                     patch.object(run15, 'paired_sources', side_effect=mock_sources), \
                     patch.object(run15, 'paired_photo_features', side_effect=lambda model, photos, *args: photos), \
                     patch.object(run17, 'regional_features', side_effect=mock_regions), \
                     patch('transformers.AutoModel.from_pretrained', side_effect=lambda *args, **kwargs: DINOv3ViTModel(tiny_cfg)):
                    local_summary, _ = run17.run_global_local(kd, fine, root/'clinical_kd', root/'mil', prepared,
                        cache, [], root, encoder, root/'global_local')
                self.assertEqual(set(local_summary.index), set(run17.ARMS))
                self.assertEqual(read_json(root/'global_local/completed.json')['student_fits'], 24)
                with patch.object(run15, 'read_json', side_effect=lambda p:
                     {'image_mean': [.5]*3, 'image_std': [.5]*3} if Path(p).name == 'preprocessor_config.json' else read(p)), \
                     patch.object(run15, 'paired_sources', return_value={}), \
                     patch.object(run15, 'paired_photo_features', side_effect=lambda model, photos, *args: photos), \
                     patch.object(run18, 'prepare_visual_study', side_effect=small_study), \
                     patch('transformers.AutoModel.from_pretrained', side_effect=lambda *args, **kwargs: DINOv3ViTModel(tiny_cfg)):
                    dual_summary, _ = run18.run_dual_representation(kd, fine, root/'clinical_kd', root/'xray_adapt',
                        prepared, cache, [], root, encoder, root/'dual')
                self.assertEqual(set(dual_summary.index), set(run18.ARMS))
                self.assertEqual(read_json(root/'dual/completed.json')['classifier_retraining_fits'], 8)
                def raw_photo_sources(photos, records, *args):
                    paths = sorted({name for visits in records.values() for row in visits for name in row['photo_paths']})
                    out = root/'source_photos'
                    out.mkdir(exist_ok=True)
                    result = {}
                    for i, name in enumerate(paths):
                        path = out/f'{i}.png'
                        Image.new('RGB',(32,32),(i%256,127,255-i%256)).save(path)
                        result[name] = str(path)
                    return result
                with patch.object(run15, 'read_json', side_effect=lambda p:
                     {'image_mean': [.5]*3, 'image_std': [.5]*3} if Path(p).name == 'preprocessor_config.json' else read(p)), \
                     patch.object(run15, 'paired_sources', side_effect=raw_photo_sources), \
                     patch.object(run15, 'paired_photo_features', side_effect=lambda model, photos, *args: photos), \
                     patch.object(run18, 'prepare_visual_study', side_effect=small_study), \
                     patch.object(run19,'EPOCHS',1), \
                     patch('transformers.AutoModel.from_pretrained', side_effect=lambda *args, **kwargs: DINOv3ViTModel(tiny_cfg)):
                    joint_summary, _ = run19.run_joint_fine_tuning(kd,fine,root/'clinical_kd',root/'xray_adapt',
                        prepared,cache,[],root,encoder,root/'joint_ft')
                self.assertEqual(set(joint_summary.index),set(run19.ARMS))
                result=read_json(root/'joint_ft/joint_ce/seed_2026/result.json')
                self.assertGreater(result['trainable_encoder_parameters'],0)
                self.assertGreater(result['optimizer_updates'],0)
                with patch.object(run15, 'read_json', side_effect=lambda p:
                     {'image_mean': [.5]*3, 'image_std': [.5]*3} if Path(p).name == 'preprocessor_config.json' else read(p)), \
                     patch.object(run15, 'paired_sources', return_value={}), \
                     patch.object(run20, 'verified_photo_sources', return_value={}), \
                     patch.object(run20, 'paired_photo_features', side_effect=lambda model, photos, *args: photos), \
                     patch('transformers.AutoModel.from_pretrained', side_effect=lambda *args, **kwargs: DINOv3ViTModel(tiny_cfg)):
                    full_summary, _ = run20.run_full_cohort(kd,fine,root/'clinical_kd',
                        prepared,cache,[],root,encoder,root/'full_cohort')
                self.assertEqual(set(full_summary.index.get_level_values('method')),set(run20.ARMS))
                self.assertIn('photo_only',set(full_summary.index.get_level_values('cohort')))
                finished = read_json(root/'full_cohort/completed.json')
                self.assertGreater(finished['full_train_visits'],finished['paired_train_visits'])
                self.assertEqual(finished['student_fits'],20)
                with patch.object(run15, 'read_json', side_effect=lambda p:
                     {'image_mean': [.5]*3, 'image_std': [.5]*3} if Path(p).name == 'preprocessor_config.json' else read(p)), \
                     patch.object(run15, 'paired_sources', return_value={}), \
                     patch.object(run21, 'verified_photo_sources', return_value={}), \
                     patch.object(run21, 'paired_photo_features', side_effect=lambda model, photos, *args: photos), \
                     patch('transformers.AutoModel.from_pretrained', side_effect=lambda *args, **kwargs: DINOv3ViTModel(tiny_cfg)):
                    quality_summary, _ = run21.run_data_quality(kd,fine,root/'clinical_kd',root/'full_cohort',
                        prepared,cache,[],root,encoder,root/'quality')
                self.assertEqual(set(quality_summary.index.get_level_values('method')),set(run21.ARMS))
                self.assertEqual(read_json(root/'quality/audit_proof.json')['label_changes'],0)
                with patch.object(run15,'read_json',side_effect=lambda p:
                     {'image_mean':[.5]*3,'image_std':[.5]*3} if Path(p).name=='preprocessor_config.json' else read(p)), \
                     patch.object(run15,'paired_sources',return_value={}), \
                     patch.object(run22,'prepare_visual_study',side_effect=small_study), \
                     patch.object(run22,'verified_photo_sources',return_value={}), \
                     patch.object(run22,'paired_photo_features',side_effect=lambda model,photos,*args:photos), \
                     patch('transformers.AutoModel.from_pretrained',side_effect=lambda *args,**kwargs:DINOv3ViTModel(tiny_cfg)):
                    multi_summary,_=run22.run_multitarget(kd,fine,root/'clinical_kd',root/'full_cohort',
                         prepared,cache,[],root,extra_root,encoder,root/'multitarget')
                self.assertEqual(set(multi_summary.index.get_level_values('method')),set(run22.ARMS))
                finished=read_json(root/'multitarget/completed.json')
                self.assertEqual(finished['additional_multi_train_visits'],1)
                self.assertEqual(finished['verified_extra_images'],2)
                with patch.object(run15,'read_json',side_effect=lambda p:
                     {'image_mean':[.5]*3,'image_std':[.5]*3} if Path(p).name=='preprocessor_config.json' else read(p)), \
                     patch.object(run15,'paired_sources',return_value={}), \
                     patch.object(run23,'prepare_visual_study',side_effect=small_study), \
                     patch.object(run23,'verified_photo_sources',return_value={}), \
                     patch.object(run23,'paired_photo_features',side_effect=lambda model,photos,*args:photos), \
                     patch('transformers.AutoModel.from_pretrained',side_effect=lambda *args,**kwargs:DINOv3ViTModel(tiny_cfg)):
                    specialist_summary,_=run23.run_specialists(kd,fine,root/'clinical_kd',root/'quality',root/'multitarget',
                        prepared,cache,[],root,extra_root,encoder,root/'specialists')
                self.assertEqual(set(specialist_summary.index.get_level_values('method')),set(run23.ARMS))
                self.assertIn('paired_photo_masked',set(specialist_summary.index.get_level_values('cohort')))
                self.assertEqual(read_json(root/'specialists/completed.json')['student_fits'],24)









    def test_run13_balanced_soft_targets(self):
        logits = np.array([[2., 1.], [0., 0.]], dtype=np.float32)
        adjusted, weights = run13.balanced_teacher_logits(logits, np.array([0, 0, 0, 1]))
        ordinary = torch.softmax(torch.from_numpy(logits)/run13.TEMPERATURE, -1)
        expected = ordinary * torch.tensor(weights, dtype=torch.float32)
        expected /= expected.sum(-1, keepdim=True)
        torch.testing.assert_close(torch.softmax(torch.from_numpy(adjusted)/run13.TEMPERATURE, -1), expected)

    def test_run14_class_mass_and_decoupled_losses(self):
        labels = np.array([0, 0, 0, 1, 1, 2])
        raw = np.array([.5, 0, .25, .1, .2, .01], dtype=np.float32)
        for uniform in (False, True):
            weights = run14.class_reliability(raw, labels, 3, uniform=uniform)
            expected = np.array([2, 2, 2] if uniform else [3, 2, 1])
            np.testing.assert_allclose(np.bincount(labels, weights=weights), expected, rtol=1e-6)
            self.assertEqual(weights[1], 0)
            self.assertAlmostEqual(weights[0] / weights[2], 2.)
        s = torch.tensor([[1., 2., 3., 0., -2., -1.], [0., 1., -1., 4., 2., 3.]], requires_grad=True)
        teacher = torch.tensor([[3., 2., 1., -2., 0., -1.], [-1., 2., 0., 1., 3., 2.]])
        y = torch.tensor([2, 4])
        target, other = run14.dkd_terms(s, teacher, y)
        t = run14.TEMPERATURE
        ordinary = run13.per_case_kl(s, teacher, t)
        p_target = (teacher / t).softmax(-1).gather(1, y[:, None]).squeeze(1)
        torch.testing.assert_close(target + (1 - p_target) * other, ordinary)
        groups = run14.frequency_groups(np.repeat(np.arange(6), [10, 8, 6, 4, 2, 1]), 6)
        group_loss = run14.group_kd(s, teacher, groups)
        self.assertTrue(torch.isfinite(group_loss).all())
        (target + other + group_loss).mean().backward()
        self.assertTrue(torch.isfinite(s.grad).all())

    def test_run15_mil_permutation_padding_and_mean_initialization(self):
        torch.manual_seed(5)
        visual = torch.randn(2, 5, 4)
        visual[..., -1] = torch.tensor([[0, 0, 1, 1, 0], [0, 1, 0, 0, 0]])
        valid = torch.tensor([[True, True, True, True, False], [True, False, False, False, False]])
        perm = torch.tensor([3, 2, 0, 4, 1])
        baseline = run6.TwoBranchMean(3, 8, 0., 2, use_xray=True).eval()
        for pooling in ('max', 'gated', 'cross_gated'):
            model = run15.TwoBranchMIL(3, 8, 0., 2, pooling).eval()
            model.load_state_dict(baseline.state_dict(), strict=False)
            pred = model(visual, valid)['logits']
            torch.testing.assert_close(pred, model(visual[:, perm], valid[:, perm])['logits'])
            changed = visual.clone()
            changed[~valid] = 100.
            torch.testing.assert_close(pred, model(changed, valid)['logits'])
            self.assertTrue(torch.isfinite(pred).all())
            if pooling != 'max':
                torch.testing.assert_close(pred, baseline(visual, valid)['logits'])

    def test_run17_region_coverage_and_global_local_pooling(self):
        from types import SimpleNamespace
        from PIL import Image
        from transformers import DINOv3ViTConfig, DINOv3ViTModel
        torch.set_num_threads(1)
        for w, h in [(11, 7), (1, 3), (8, 16)]:
            covered = np.zeros((h, w), dtype=bool)
            for x1, y1, x2, y2 in run17.crop_boxes(w, h):
                self.assertTrue(0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h)
                covered[y1:y2, x1:x2] = True
            self.assertTrue(covered.all())
        tiny = DINOv3ViTModel(DINOv3ViTConfig(image_size=32, hidden_size=32, intermediate_size=64,
            num_hidden_layers=3, num_attention_heads=4))
        study = SimpleNamespace(size=32, processor={'image_mean':[.5]*3, 'image_std':[.5]*3},
            device=torch.device('cpu'), precision=torch.float16,
            photos=SimpleNamespace(metadata={'dimensions':{'student':64}}))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'image.png'
            Image.new('RGB',(43,30),(64,128,192)).save(path)
            desc = run17.regional_features(tiny, ['image'], {'image':str(path)}, study)
            self.assertEqual(desc['image'].shape,(4,64))
            np.testing.assert_allclose(np.linalg.norm(desc['image'].astype(np.float32),axis=1),1,rtol=1e-3)
        model = run17.GlobalLocalMax(3,8,0.,2).eval()
        visual = torch.randn(1,5,4)
        visual[..., -1] = torch.tensor([[0,1,2,3,0]])
        mask = torch.tensor([[True,True,True,True,False]])
        pred = model(visual,mask)['logits']
        perm = torch.tensor([3,2,4,0,1])
        torch.testing.assert_close(pred,model(visual[:,perm],mask[:,perm])['logits'])
        changed = visual.clone()
        changed[~mask] = 100.
        torch.testing.assert_close(pred,model(changed,mask)['logits'])

    def test_run18_balanced_contrastive_and_view_masks(self):
        torch.manual_seed(32)
        z = torch.randn(4,5,requires_grad=True)
        labels = torch.tensor([0,0,0,1])
        proto = torch.randn(3,5,requires_grad=True)
        loss = run18.balanced_contrastive(z,labels,proto)
        combined = torch.nn.functional.normalize(torch.cat((z,proto)),dim=1)
        all_labels = torch.cat((labels,torch.arange(3)))
        expected=[]
        for i in range(len(z)):
            sim = combined[i]@combined.T/run18.BCL_TEMPERATURE
            valid = torch.arange(len(combined))!=i
            denom = sum(sim[valid & (all_labels==c)].exp().mean() for c in range(3))
            expected.append(denom.log()-sim[valid & (all_labels==labels[i])].mean())
        torch.testing.assert_close(loss,torch.stack(expected).mean())
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all() and torch.isfinite(proto.grad).all())
        visual = torch.randn(2,4,5)
        visual[...,-1] = torch.tensor([[0,0,1,1],[0,1,0,0]])
        valid = torch.tensor([[True,True,True,True],[True,True,False,False]])
        for _ in range(20):
            kept=run18.view_mask(visual,valid)
            self.assertTrue((kept & ~valid).sum()==0)
            self.assertTrue((kept & (visual[...,-1]==0)).any(1).all())
            self.assertTrue((kept & (visual[...,-1]==1)).any(1).all())

    def test_run19_differentiable_paired_packing(self):
        photo=torch.randn(3,5,requires_grad=True)
        xray=torch.randn(3,5,requires_grad=True)
        visual,mask=run19.pack_modalities(photo,xray,[1,2],[2,1])
        torch.testing.assert_close(visual[0,:, -1],torch.tensor([0.,1.,1.]))
        torch.testing.assert_close(visual[1,:, -1],torch.tensor([0.,0.,1.]))
        self.assertTrue(mask.all())
        visual[...,:-1].sum().backward()
        torch.testing.assert_close(photo.grad,torch.ones_like(photo))
        torch.testing.assert_close(xray.grad,torch.ones_like(xray))

    def test_run20_bag_weight_and_matched_draws(self):
        records=[{'bag_signature':'x'},{'bag_signature':'x'},{'bag_signature':'y'}]
        w=run20.bag_weights(records)
        self.assertAlmostEqual(float(w[:2].sum()),float(w[2]))
        self.assertAlmostEqual(float(w.mean()),1.)
        epochs=list(run20.epoch_draws(7,3,2026,4))
        self.assertEqual(len(epochs),4)
        self.assertTrue(all(len(x)==3 for x in epochs))
        self.assertEqual(set(sum(epochs[:3],[])),set(range(7)))
        self.assertEqual(epochs,list(run20.epoch_draws(7,3,2026,4)))

    def test_run21_class_mass_and_consensus_flags(self):
        y=np.array([0,0,0,1,1,1])
        v=np.array([[.9,.1],[.8,.2],[.05,.95],[.1,.9],[.2,.8],[.95,.05]])
        c=np.array([[.8,.2],[.9,.1],[.1,.9],[.2,.8],[.1,.9],[.1,.9]])
        flags,_,_=run21.consensus_flags(v,c,y)
        np.testing.assert_array_equal(flags,[False,False,True,False,False,False])
        w=run21.class_normalize(np.where(flags,.5,1.),y,2)
        np.testing.assert_allclose(np.bincount(y,weights=w),[3,3])
        g=run21.group_weights(y,np.array(['a','a','b','c','d','d']),2)
        np.testing.assert_allclose(np.bincount(y,weights=g),[3,3])
        self.assertAlmostEqual(float(g[0]+g[1]),float(g[2]))

    def test_run22_observed_target_objectives(self):
        logits=torch.tensor([[3.,1.,0.],[1.,2.,3.]],requires_grad=True)
        known=torch.tensor([[1.,0.,0.],[0.,1.,1.]])
        prior=torch.tensor([1.,2.,4.])
        set_loss=run22.observed_loss(logits,known,'multi_set',prior)
        uniform=run22.observed_loss(logits,known,'multi_uniform',prior)
        tail=run22.observed_loss(logits,known,'multi_tail',prior)
        lp=logits.log_softmax(1)
        torch.testing.assert_close(set_loss[0],-lp[0,0])
        torch.testing.assert_close(set_loss[1],-lp[1,1:].logsumexp(0))
        torch.testing.assert_close(uniform[1],-lp[1,1:].mean())
        torch.testing.assert_close(tail[1],-(lp[1,1]*2+lp[1,2]*4)/6)
        (set_loss+uniform+tail).mean().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_run23_fractional_groups_and_missing_xray(self):
        known=np.array([[1,0],[1,0],[0,1],[1,1]],dtype=np.float32)
        groups=np.array(['a','a','b','b'])
        weights,mass=run23.fractional_group_weights(known,groups)
        np.testing.assert_allclose(mass,(known/known.sum(1,keepdims=True)).sum(0))
        self.assertAlmostEqual(float(weights.sum()),4.)
        self.assertAlmostEqual(float(weights[0]),float(weights[1]))
        torch.manual_seed(11)
        visual=torch.randn(2,4,4)
        visual[...,-1]=torch.tensor([[0,0,1,1],[0,0,1,0]])
        mask=torch.tensor([[True,True,True,True],[True,True,False,False]])
        for residual in (False,True):
            model=run23.SpecialistMax(3,8,0.,2,residual).eval()
            out=model(visual,mask)
            torch.testing.assert_close(out['logits'][1],out['photo_logits'][1])
            self.assertEqual(out['xray_present'].tolist(),[True,False])
            masked=run23.PhotoMaskedStudent(model)(visual,mask)
            torch.testing.assert_close(masked['logits'],out['photo_logits'])
            if residual:
                torch.testing.assert_close(out['logits'],out['photo_logits'])
            out['logits'].sum().backward()
            self.assertTrue(torch.isfinite(model.photo_head[-1].weight.grad).all())

    def test_run6_modalities_and_padding(self):
        torch.manual_seed(7)
        masked = run6.TwoBranchMean(3, 8, 0., 2, use_xray=False).eval()
        full = run6.TwoBranchMean(3, 8, 0., 2, use_xray=True).eval()
        full.load_state_dict(masked.state_dict())
        bag = torch.tensor([[[0., 1., 0., 0.], [1., 0., 0., 1.], [0., 7., 9., 0.]]])
        changed = bag.clone()
        changed[:, 1, :3] = torch.tensor([0., 0., 5.])
        mask = torch.tensor([[True, True, False]])
        with torch.no_grad():
            torch.testing.assert_close(masked(bag, mask)['logits'], masked(changed, mask)['logits'])
            self.assertFalse(torch.allclose(full(bag, mask)['logits'], full(changed, mask)['logits']))
            torch.testing.assert_close(full(bag, mask)['logits'], full(bag[:, :2], mask[:, :2])['logits'])
