"""Pinned comparison gate, published equation-core checks and raw external-input diagnostics."""
import json
import io
import unittest
import csv
from pathlib import Path
from src.config import read_config, is_within, canonical_hash
from src.contracts import ConfigurationError
from src.utils.provenance import sha256_file, write_json

NAME = 'Published Comparators and External Readiness'


def checked_child(parent, name):
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts or '\\' in str(name):
        raise ConfigurationError('Unsafe recorded artifact path: ' + str(name))
    path = parent / relative
    if path.is_symlink() or not is_within(path, parent):
        raise ConfigurationError('Recorded artifact escapes its run: ' + str(name))
    return path


def verify_learning_parent(root, pin, log):
    parent = checked_child(root / 'outputs', pin['run_id'])
    for name, field in [('run_manifest.json', 'manifest_sha256'),
                        ('review/package_manifest.json', 'package_manifest_sha256')]:
        path = checked_child(parent, name)
        if not path.is_file() or sha256_file(path) != pin[field]:
            raise ConfigurationError('Reviewed Learning record changed or missing: ' + name)
    manifest = json.loads((parent / 'run_manifest.json').read_text(encoding='utf-8'))
    if manifest['run_id'] != pin['run_id'] or manifest['exit_code'] != 0 or manifest['status'] != \
            'LEARNING_BASELINES_AND_MATCHED_CONTROLS_COMPLETED_REQUIRES_REVIEW':
        raise ConfigurationError('Reviewed Learning run did not complete')
    entries = json.loads((parent / 'review/package_manifest.json').read_text(encoding='utf-8'))['files']
    for i, row in enumerate(entries, 1):
        path = checked_child(parent, row['path'])
        if not path.is_file() or path.stat().st_size != row['size_bytes'] or sha256_file(path) != row['sha256']:
            raise ConfigurationError('Reviewed Learning artifact changed: ' + row['path'])
        if i % 100 == 0:
            log('Verified reviewed Learning artifacts: %d / %d', i, len(entries))
    summary = json.loads((parent / 'audit/LEARNING_SUMMARY.json').read_text(encoding='utf-8'))
    expected = dict(models_fitted=18, models_reused=54, models_present=72,
                    short_training_backend='NUMPY_ORIGINAL_FLOAT64',
                    repetitions=3, methods_per_repetition=31,
                    role_method_repetition_records=279, omitted_required_trials=0,
                    F5_checks=81, F5_passed=True, all_fitted_before_held_replay=True, passed=True)
    if any(summary.get(k) != v for k, v in expected.items()):
        raise ConfigurationError('Reviewed Learning summary coverage differs')
    ledger=checked_child(parent,'calibration/FROZEN_BEFORE_ROLE_EVALUATION.json')
    if sha256_file(ledger)!=summary['calibration_ledger_sha256'] or json.loads(ledger.read_text())['held_results_used'] is not False:
        raise ConfigurationError('Reviewed FIT calibration ledger differs')
    return dict(stage_name='Learning, Baselines and Matched Controls',
                run_id=pin['run_id'], manifest_path=str(parent / 'run_manifest.json'),
                manifest_sha256=pin['manifest_sha256'], status=manifest['status'],
                manifest_files_verified=len(entries),
                scope='All compact review entries; omitted full arrays are not rehashed or replayed by this prerequisite audit.')


def method_cards(config):
    if config.get('enabled_detector_replays') != []:
        raise ConfigurationError('No published detector replay is source-to-code verified in this readiness-only release.')
    cards = config['methods']
    if {c['id'] for c in cards} != {'PADS_O', 'CECCATO_IMU_GLRT', 'ROTHMAIER_METRIC_COMBINATION'}:
        raise ConfigurationError('Required published-method coverage changed')
    result = []
    for card in cards:
        if card.get('implementation_status') != 'NOT_REPRODUCED':
            raise ConfigurationError('A literature card cannot certify a detector implementation')
        if not card.get('source_urls') or not card.get('unresolved'):
            raise ConfigurationError('Missing published-method source or unresolved requirements')
        result.append(dict(card, development_replay_executed=False,
                           paper_result_available=False, faithful_reproduction=False))
    return result


def external_inventory(root, config):
    if config['reference_as_operational_gnss'] is not False:
        raise ConfigurationError('External reference cannot be operational GNSS')
    drives = config['drives']
    if len(drives) != 2 or {d['role'] for d in drives} != {'CALIBRATION_ONLY', 'HELD_EVALUATION'}:
        raise ConfigurationError('External calibration and held roles must be separate')
    paths = []
    result = []
    for drive in drives:
        raw = Path(drive['directory']).expanduser()
        path = (raw if raw.is_absolute() else root / raw).resolve()
        if any(is_within(path, other) or is_within(other, path) for other in paths):
            raise ConfigurationError('External drive directories overlap')
        paths.append(path)
        rows, overflow = [], False
        if path.is_dir() and not path.is_symlink():
            for entry in sorted(path.rglob('*')):
                if entry.is_symlink():
                    raise ConfigurationError('External inventory contains a symbolic link: ' + str(entry))
                if entry.is_file():
                    if len(rows) >= 400:
                        overflow = True
                        break
                    from src.data.external_audit import inspect_sensor_file
                    if entry.suffix.lower() in ('.bag','.mcap','.mp4'):
                        details=dict(size_bytes=entry.stat().st_size,diagnostics=dict(status='UNNEEDED_BULK_PRODUCT_NOT_READ'))
                    else:
                        try:details=inspect_sensor_file(entry)
                        except (OSError,ValueError,csv.Error) as error:
                            details=dict(size_bytes=entry.stat().st_size,diagnostics=dict(status='INPUT_REQUIRES_REVIEW',error=str(error)))
                    rows.append(dict(path=entry.relative_to(path).as_posix(), **details))
        result.append(dict(name=drive['name'], role=drive['role'], directory=str(path),
                           exists=path.is_dir(), files=rows, inventory_truncated=overflow,
                           numeric_sensor_audit_completed=False, operational_PVT_verified=False,
                           time_and_extrinsics_verified=False, reference_numeric_values_read=False))
    return dict(dataset=config['dataset'], official_source=config['official_source'],
                role_assignment='DECLARED_BEFORE_EXTERNAL_DETECTOR_SCORING',
                drives=result, transfer_recipe=config['transfer_recipe'],
                files_downloaded_by_this_run=False,
                readiness_passed=False,
                unresolved=(['Required drive files are missing; see per-drive inventory.'] if any(not d['exists'] or not d['files'] for d in result) else [])+[
                            'Audit file formats, sensor axes/units, timing and antenna/IMU reference points.',
                            'Verify a causal forward-only operational GNSS solution from measurement data; reference cannot replace it.',
                            'Audit the predeclared F9P splitter receiver; do not bridge the ordinary-F9P blackout or choose a receiver from held detection results.',
                            'Implement and verify the sensor adapter and permitted calibration on the calibration drive.',
                            'Freeze actual file hashes, transfer quantities and attack protocol before held scoring.'])


def run_readiness(root, bundle, out, log):
    comparator_config=root/'configs/comparisons/published_execution.yaml'
    if comparator_config.is_file() and read_config(comparator_config).get('enabled',False):
        from src.experiments.published_calibration import run_published_calibration
        return run_published_calibration(root,bundle,out,log)
    normal_config=root/'configs/data/external_normal.yaml'
    if normal_config.is_file() and read_config(normal_config).get('enabled',False):
        from src.experiments.external_normal import run_external_normal
        return run_external_normal(root,bundle,out,log)
    physical_config=root/'configs/data/external_physical.yaml'
    if physical_config.is_file() and read_config(physical_config).get('enabled',False):
        from src.experiments.external_physical import run_external_physical
        return run_external_physical(root,bundle,out,log)
    published = read_config(root / 'configs/comparisons/published_methods.yaml')
    external = read_config(root / 'configs/data/external.yaml')
    parent = verify_learning_parent(root, published['accepted_learning_parent'], log)
    suite=unittest.TestSuite()
    for name in ('test_published_external_readiness','test_external_sensor_audit','test_pads_source_core'):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromName('tests.'+name))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromName('tests.test_urbannav_inputs'))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromName('tests.test_receiver_stream'))
    stream=io.StringIO();tests=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    (out/'audit/readiness_tests.txt').write_text(stream.getvalue(),encoding='utf-8')
    write_json(out/'audit/readiness_tests.json',dict(tests_run=tests.testsRun,passed=tests.wasSuccessful(),failures=len(tests.failures),errors=len(tests.errors)))
    if not tests.wasSuccessful():raise ConfigurationError('Published/source/input verification tests failed')
    cards = method_cards(published)
    registry=read_config(root/'configs/comparisons/source_registry.yaml')
    write_json(out/'audit/SOURCE_TO_CODE_MAP.json',registry)
    for card in cards:
        card['equation_core_tested']=card['id']=='PADS_O'
        card['full_sensor_adapter_verified']=False
    write_json(out/'audit/PADS_EQUATION_CORE_VERIFICATION.json',dict(
        source=registry['PADS_O']['source'],equations_checked=[5,6,7,10,12,15,16,17],
        passed=True,full_detector_reproduced=False,
        unresolved=['World-frame operational motion and initialization adapter','GP/kernel selection','Complete LODA fitting recipe','Causal screening feedback integration']))
    readiness = external_inventory(root, external)
    from src.data.urbannav_inputs import run_input_preparation
    input_preparation = run_input_preparation(root,external,out,log)
    readiness['input_preparation_passed']=input_preparation['input_preparation_passed']
    for inventory,prepared in zip(readiness['drives'],input_preparation['drives']):
        inventory['timestamped_input_preparation_passed']=prepared['input_preparation_passed']
        inventory['numeric_sensor_audit_completed']=prepared.get('imu',{}).get('passed',False)
        inventory['time_and_extrinsics_verified']=False
        inventory['operational_PVT_verified']=False
        inventory['note']='Preparation diagnostics are in EXTERNAL_INPUT_PREPARATION.json; operational approval remains separate.'
    write_json(out / 'audit/published_method_cards.json', cards)
    write_json(out / 'audit/external_readiness.json', readiness)
    downloads=[]
    for drive in external['drives']:
        for kind,url in drive.get('downloads',{}).items():
            downloads.append(dict(drive=drive['name'],role=drive['role'],product=kind,directory=drive['directory'],official_link=url))
    from src.data.texcup import write_csv
    write_csv(out/'external/REQUIRED_DOWNLOADS.csv',downloads)
    write_json(out/'external/TRANSFER_BOUNDARY.json',external['transfer_recipe'])
    protocol = dict(stage_name=NAME, mode='TIMESTAMPED_EXTERNAL_INPUT_PREPARATION',
                    reviewed_learning_parent=parent,
                    published_config_sha256=canonical_hash(published),
                    external_config_sha256=canonical_hash(external),
                    held_external_detector_results_used=False,
                    training_run=False, detector_replay_run=False,
                    full_experiment_manifest_frozen=False,
                    interpretation='Roles and intended transfer are registered; actual input and method verification remain open.')
    write_json(out / 'audit/READINESS_PROTOCOL.json', protocol)
    reasons = ['No published detector has a completed verified source-to-code/input mapping.'] + readiness['unresolved']
    result = dict(stage_name=NAME, activity_name='Timestamped External Input Preparation',parent_artifact=parent,
                  prerequisite_audit_completed=True, readiness_passed=False,
                  timestamped_input_preparation_passed=input_preparation['input_preparation_passed'],
                  source_core_equations_tested=True, tests_passed=True,
                  published_comparators_executed=0, external_evaluation_executed=False,
                  training_run=False, detector_run=False, unresolved=reasons,
                  next_stage_started=False,
                  interpretation='Useful prerequisite records only; this is not a completed published-comparison/external-validation stage.')
    write_json(out / 'audit/READINESS_SUMMARY.json', result)
    (out / 'REPORT.md').write_text('# ' + NAME + '\n\nTimestamped input preparation completed with status: '+
        str(input_preparation['input_preparation_passed'])+'. See audit/EXTERNAL_INPUT_PREPARATION.json. '
        'Full readiness remains incomplete; no fitting or detector replay was run.\n\n' +
        '\n'.join('- ' + r for r in reasons) + '\n', encoding='utf-8')
    for card in cards:
        log('%s: NOT_REPRODUCED; %s', card['id'], '; '.join(card['unresolved']))
    for drive in readiness['drives']:
        log('External %s (%s): %d files; timestamped input preparation %s; operational approval pending.',
            drive['name'], drive['role'], len(drive['files']),str(drive['timestamped_input_preparation_passed']))
    log('Prerequisite audit completed; published comparisons and external validation remain incomplete.')
    return result
