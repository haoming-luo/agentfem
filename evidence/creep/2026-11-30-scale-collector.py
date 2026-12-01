"""Collect compact completed measurements, keeping raw records unchanged."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import statistics

parser = argparse.ArgumentParser()
parser.add_argument('source', type=Path)
parser.add_argument('destination', type=Path)
parser.add_argument('--baseline-commit', default='44c415ef')
parser.add_argument('--candidate-commit', default='2c86c3c4')
args = parser.parse_args()
for process in args.source.glob('*process.json'):
    status = json.loads(process.read_text())
    assert status['returncode'] == 0 and status['stop'] is None, process
if args.destination.exists():
    assert not any(args.destination.iterdir()), 'Refusing to overwrite collected evidence'
else:
    args.destination.mkdir(parents=True)
summaries = []
for count in (512, 8000):
    samples = {'A': [], 'B': []}
    construction = {'A': [], 'B': []}
    hashes = {}
    policies, fixtures = set(), set()
    missing_fixture_hashes = []
    for label in ('A1', 'B1', 'B2', 'A2'):
        path = args.source / f'{count}-{label}.json'
        report = json.loads(path.read_text())
        # Earlier finished blocks predate the explicit completion field. The
        # successful process record and exact warmup/repeat count remain required.
        assert report.get('complete', True) and report['cells'] == count and report['increments'] == 16
        assert len(report['records']) == 4 and report['records'][0]['warmup']
        assert all(row['accepted'] == row['attempted'] == 16 for row in report['records'])
        key = label[0]
        policies.add(report.get('requested_factor_solver'))
        if report.get('fixture_sha256'):
            fixtures.add(report['fixture_sha256'])
        else:
            missing_fixture_hashes.append(label)
        if key in hashes:
            assert hashes[key] == report['kernel_sha256']
        hashes[key] = report['kernel_sha256']
        samples[key].extend(row['solve_seconds'] for row in report['records'][1:])
        construction[key].extend(row['construction_seconds'] for row in report['records'][1:])
    comparison = json.loads((args.source / f'{count}-comparison.json').read_text())
    assert comparison['passed']
    reviewed = args.source / f'{count}-comparison-reviewed.json'
    if reviewed.is_file():
        comparison = json.loads(reviewed.read_text())
    assert len(policies) == 1 and len(fixtures) <= 1
    assert comparison['passed']
    strict = args.source / f'{count}-strict-state.json'
    if strict.exists():
        assert json.loads(strict.read_text())['passed']
    else:
        assert comparison['strict_state']['passed']
        assert comparison['strict_state']['relative_tolerance'] <= 1.e-10
        assert comparison['strict_state']['absolute_tolerance'] <= 1.e-12
    a, b = (statistics.median(samples[key]) for key in ('A', 'B'))
    summaries.append({
        'cells': count, 'physical_windows': 16,
        'baseline': {'samples_seconds': samples['A'], 'median_seconds': a,
                     'range_seconds': [min(samples['A']), max(samples['A'])]},
        'candidate': {'samples_seconds': samples['B'], 'median_seconds': b,
                      'range_seconds': [min(samples['B']), max(samples['B'])]},
        'median_solve_time_reduction_percent': 100*(1-b/a),
        'construction_samples_seconds': construction,
        'kernel_sha256': hashes, 'accepted_path_comparison_passed': True,
        'requested_factor_solver': next(iter(policies)),
        'fixture_sha256_observations': sorted(fixtures),
        'blocks_without_recorded_fixture_hash': missing_fixture_hashes,
        'field_comparison': comparison['fields'],
    })
artifacts = []
for source in sorted(args.source.glob('*.json')):
    # Partial files duplicate finished repetitions; leave them at their source.
    if '.partial.' in source.name:
        continue
    target = args.destination / source.name
    shutil.copyfile(source, target)
    artifacts.append({'file': target.name, 'sha256': hashlib.sha256(target.read_bytes()).hexdigest()})
report = {
    'baseline_commit': args.baseline_commit, 'candidate_numerical_commit': args.candidate_commit,
    'sequence': ['A1', 'B1', 'B2', 'A2'], 'warmups_per_block': 1,
    'measured_repeats_per_block': 3, 'scope': 'Fixed implicit thermal-creep fixture; no composite-contact claim.',
    'source_directory': str(args.source.resolve()), 'measurements': summaries,
    'artifacts': artifacts,
    'heavy_arrays': 'Accepted-path NPZ files remain at source; comparisons and generator are retained.',
}
report['array_sha256'] = {}
manifest = args.source.parent/'manifest.json'
if manifest.is_file():
    report['host'] = json.loads(manifest.read_text())['host']
for array in sorted(args.source.glob('*.npz')):
    digest = hashlib.sha256()
    with array.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    report['array_sha256'][array.name] = digest.hexdigest()
(args.destination / 'summary.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(summaries, indent=2))
