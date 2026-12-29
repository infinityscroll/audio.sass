"""Verify the exact archived development run, not a replica. No device or model."""
from pathlib import Path

from . import challenge as c
from audio_sass.evidence import required, file_hash

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parents[1] / 'results' / 'ordered_next'
INDEX = '3205485286760d4c8b788d91f502f69ab423889e411ba8b73582337b395e7dd9'
SOURCE = 'feb53012ec6790d445bc46cfa18e1d88e38b6255'
FLASH = 'f18f4b00edf66ebe49dd1899ed6fe508ba17ef5c1c3a2bd57e77dd760e7c20cc'


def inventory(root):
    index = root / 'INDEX.sha256'
    paths = sorted(root.rglob('*'))
    required(not any(p.is_symlink() for p in paths), 'link in archive')
    actual = ''.join(f'{file_hash(p)}  {p.relative_to(root).as_posix()}\n' for p in paths
                     if p.is_file() and p != index)
    required(file_hash(index) == INDEX and actual.encode() == index.read_bytes(),
             'different Ordered Next development archive')
    evidence = c.read(root / 'evidence.json')
    required(evidence['source'] == SOURCE and not evidence['release_qualified']
             and evidence['linked_voxtral_source'] == c.REVISION and evidence['hardware'] == c.PRO
             and all(file_hash(HERE / k) == v for k, v in evidence['code_sha256'].items())
             and all(stage['exit_status'] == 0 for stage in evidence['stages'].values()), 'study drift')
    canary = evidence['canary']
    required(canary['cubin_sha256'] == c.build.NEXT_IMAGE
             and file_hash(HERE.parent / 'ordered4' / 'safe.cpp') == canary['source_sha256'], 'canary drift')
    passed = (root / 'canary.txt').read_text().splitlines()
    required(passed == ['PASS: 22 cases; exact uniform means, complete KV incl untouched slots'],
             'canary incomplete')
    for tool in ('memcheck', 'initcheck', 'synccheck', 'racecheck'):
        summary = ('RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)'
                   if tool == 'racecheck' else 'ERROR SUMMARY: 0 errors')
        required((root / (tool+'.txt')).read_text().splitlines() ==
                 ['========= COMPUTE-SANITIZER', *passed, '========= '+summary], 'incomplete '+tool)


def verify(root=ARCHIVE):
    inventory(root)
    plan = c.read(root / 'plan.json')
    host = c.read(root / 'host.json')
    required(all(host[k] == plan['identity'][k] for k in ('python', 'device', 'driver', 'torch', 'cuda'))
             and 'sm_120' in host['arch_list'], 'host mismatch')
    receipt = c.read(root / 'comparison.json')
    required(file_hash(c.build.PATCH) == receipt['patch_sha256'], 'patch drift')
    for arm, label in (('next', c.NEXT), ('v1', c.V1)):
        native = plan['setup'][label]['native']
        built = c.read(root / f'build-{arm}.json')
        required(built == {k: v for k, v in native.items() if k not in ('selected', 'kernels')},
                 'programs differ from build')
        for op, properties in receipt[arm]['resources'].items():
            required(all(properties[k] == v for k, v in built['functions'][op].items()),
                     'static and measured programs differ')
    # Re-evaluate the original protocol and every paired draw from raw events.
    summary = c.summarize(root, FLASH)
    required(c.bench._same(summary, c.read(root / 'summary.json')), 'stale result')
    return summary


if __name__ == '__main__':
    checked = verify()
    print('One development visit,', checked['observations'], 'event timings, archived records only.')
    for phase in ('full', 'fill', 'all'):
        result = checked['metrics'][phase]
        print(phase, 'p50 reduction vs v1: %.3f%%, vs best FA2: %.3f%%' % (
            100*result['vs_v1']['p50']['reduction'], 100*result['vs_flash']['p50']['reduction']))
    print('All-tick mean (us):', {k: round(1000*result['timings'][k]['mean'], 3) for k in (c.V1, c.NEXT)})
