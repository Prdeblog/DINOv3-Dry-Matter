"""Run seeds concurrently for each configured source, one source at a time."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/paper.yaml')
    parser.add_argument('--seed', type=int, action='append',
                        help='Run only these seeds; repeat --seed for multiple seeds')
    parser.add_argument('--device', help='Override training.device, e.g. cuda:0')
    parser.add_argument('--architecture', help='Override model.architecture in the YAML')
    parser.add_argument('--source', choices=('camera', 'phone'), action='append',
                        help='Override data.sources; repeat to choose source order')
    args = parser.parse_args()
    config_path = Path(args.config).expanduser()
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    with config_path.open(encoding='utf-8') as stream:
        config = yaml.safe_load(stream)

    experiment = config['experiment']
    seeds = args.seed if args.seed is not None else experiment.get('seeds', [experiment['seed']])
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int for s in seeds):
        raise ValueError('experiment.seeds must be a nonempty list of integers')
    if len(set(seeds)) != len(seeds):
        raise ValueError('Each seed must be unique')
    sources = args.source if args.source is not None else config['data'].get('sources', [config['data'].get('source', 'camera')])
    if not isinstance(sources, list) or not sources or any(s not in ('camera', 'phone') for s in sources):
        raise ValueError('data.sources must be a nonempty list containing camera and/or phone')
    if len(set(sources)) != len(sources):
        raise ValueError('Each source must be unique')
    architecture = args.architecture or config['model'].get('architecture', 'dinov3')
    outputs = {}
    for source in sources:
        for seed in seeds:
            out = Path(str(experiment['output_dir']).format(
                seed=seed, source=source, architecture=architecture)).expanduser()
            if not out.is_absolute():
                out = ROOT / out
            outputs[(source, seed)] = out.resolve()
    if len(set(outputs.values())) != len(outputs):
        raise ValueError('Each source and seed needs a separate output directory; include {source} and {seed} in experiment.output_dir')
    for out in outputs.values():
        if any((out / name).exists() for name in ('last_biomass.pt', 'best_biomass.pt', 'biomass_history.csv', 'train.log', 'status.json')):
            raise RuntimeError('Refusing to overwrite existing training data in {}'.format(out))

    def update(out, seed, state, **details):
        status = {'status': state, 'seed': seed,
                  'updated_utc': datetime.now(timezone.utc).isoformat(), **details}
        temp = out / 'status.tmp'
        temp.write_text(json.dumps(status, indent=2), encoding='utf-8')
        temp.replace(out / 'status.json')

    with ExitStack() as stack:
        processes = []
        failed = False
        try:
            for source in sources:
                processes = []
                print('Starting source {}'.format(source), flush=True)
                for seed in seeds:
                    out = outputs[(source, seed)]
                    out.mkdir(parents=True, exist_ok=True)
                    log = stack.enter_context((out / 'train.log').open('x', encoding='utf-8'))
                    command = [sys.executable, '-u', str(ROOT / 'train_biomass.py'),
                               '--config', str(config_path), '--seed', str(seed), '--source', source]
                    if args.device:
                        command.extend(['--device', args.device])
                    if args.architecture:
                        command.extend(['--architecture', args.architecture])
                    proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                    processes.append((seed, out, proc))
                    update(out, seed, 'running', training_pid=proc.pid, source=source)
                    print('Started {} seed {} (PID {}): {}'.format(source, seed, proc.pid, out), flush=True)
                failed = False
                for seed, out, proc in processes:
                    rc = proc.wait()
                    update(out, seed, 'completed' if rc == 0 else 'failed', return_code=rc, source=source)
                    print('{} seed {} finished with exit code {}'.format(source, seed, rc), flush=True)
                    failed |= rc != 0
                if failed:
                    print('Source {} failed; remaining sources will not start'.format(source), flush=True)
                    break
        except BaseException:
            for seed, out, proc in processes:
                if proc.poll() is None:
                    proc.terminate()
                rc = proc.wait()
                update(out, seed, 'interrupted', return_code=rc)
            raise
    if failed:
        raise SystemExit(1)
if __name__ == '__main__':
    main()
