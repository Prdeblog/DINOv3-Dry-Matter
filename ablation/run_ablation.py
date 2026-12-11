"""Run configured DINOv3 ablations using the program's training workflow.

Example from the program directory:
  python ablation/run_ablation.py --config ablation/ablation.yaml --device cuda:0

Variants and sources run in sequence; the selected seeds run concurrently for
each variant/source. Outputs are separate and existing runs are never replaced.
"""

import argparse
from contextlib import ExitStack
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "baseline": {"use_mscale": False, "use_dpa": False},
    "mscale": {"use_mscale": True, "use_dpa": False},
    "dpa": {"use_mscale": False, "use_dpa": True},
}


def make_plan(config, variants=None, seeds=None, sources=None):
    defined = config["ablation"]["variants"]
    if defined != EXPECTED:
        raise ValueError("ablation.variants must specify exactly the three requested combinations")
    variants = variants if variants is not None else list(defined)
    seeds = seeds if seeds is not None else config["experiment"]["seeds"]
    sources = sources if sources is not None else config["data"]["sources"]
    for name, values in (("variants", variants), ("seeds", seeds), ("sources", sources)):
        if not isinstance(values, list) or not values or len(set(values)) != len(values):
            raise ValueError(f"{name} must be a nonempty list without duplicates")
    if any(v not in EXPECTED for v in variants):
        raise ValueError("Unknown ablation variant")
    if any(type(seed) is not int for seed in seeds):
        raise ValueError("Seeds must be integers")
    if any(source not in ("camera", "phone") for source in sources):
        raise ValueError("Sources must be camera and/or phone")
    plan = []
    for variant in variants:
        for source in sources:
            for seed in seeds:
                cfg = deepcopy(config)
                cfg["model"].update(defined[variant])
                cfg["experiment"]["seed"] = seed
                cfg["data"]["source"] = source
                template = cfg["experiment"]["output_dir"]
                output = Path(template.format(variant=variant, seed=seed, source=source,
                                              architecture=cfg["model"]["architecture"]))
                output = (ROOT / output).resolve() if not output.is_absolute() else output.resolve()
                cfg["experiment"]["output_dir"] = str(output)
                plan.append((variant, source, seed, output, cfg))
    if len({item[3] for item in plan}) != len(plan):
        raise ValueError("Each variant, seed and source requires a unique output directory")
    return plan


def update_status(output, variant, source, seed, state, **details):
    data = {"status": state, "variant": variant, "source": source, "seed": seed,
            "updated_utc": datetime.now(timezone.utc).isoformat(), **details}
    tmp = output / "status.tmp"
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(output / "status.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="ablation/ablation.yaml")
    parser.add_argument("--device", help="Override training.device, e.g. cuda:0")
    parser.add_argument("--variant", choices=tuple(EXPECTED), action="append")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--source", choices=("camera", "phone"), action="append")
    args = parser.parse_args()
    path = Path(args.config).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    plan = make_plan(config, args.variant, args.seed, args.source)
    for _, _, _, output, _ in plan:
        if output.exists() and any(output.iterdir()):
            raise RuntimeError(f"Refusing to overwrite existing output: {output}")
    for variant in dict.fromkeys(item[0] for item in plan):
        for source in dict.fromkeys(item[1] for item in plan if item[0] == variant):
            group = [item for item in plan if item[0] == variant and item[1] == source]
            processes = []
            with ExitStack() as stack:
                try:
                    for _, _, seed, output, cfg in group:
                        output.mkdir(parents=True, exist_ok=True)
                        config_path = output / "config.yaml"
                        config_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
                                               encoding="utf-8")
                        log = stack.enter_context((output / "train.log").open("x", encoding="utf-8"))
                        command = [sys.executable, "-u", str(ROOT / "train_biomass.py"),
                                   "--config", str(config_path)]
                        if args.device:
                            command.extend(["--device", args.device])
                        proc = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                        processes.append((seed, output, proc))
                        update_status(output, variant, source, seed, "running", training_pid=proc.pid)
                        print(f"Started {variant} {source} seed {seed}: PID {proc.pid}", flush=True)
                    failed = False
                    for seed, output, proc in processes:
                        rc = proc.wait()
                        update_status(output, variant, source, seed,
                                      "completed" if rc == 0 else "failed", return_code=rc)
                        print(f"Finished {variant} {source} seed {seed}: exit {rc}", flush=True)
                        failed |= rc != 0
                    if failed:
                        raise RuntimeError(f"Training failed for {variant}/{source}; check train.log")
                except BaseException:
                    for seed, output, proc in processes:
                        if proc.poll() is None:
                            proc.terminate()
                            rc = proc.wait()
                            update_status(output, variant, source, seed, "interrupted", return_code=rc)
                    raise


if __name__ == "__main__":
    main()
