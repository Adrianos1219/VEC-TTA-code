#!/usr/bin/env python3
"""Paper sampling, independent instance adaptation, and prediction export."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from PIL import Image

from vectta import VECTTA
from vectta.config import load_config
from vectta.data import build_question, is_hallubench, load_image, read_records, sample_id, select_instances


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Select inputs, adapt independently to each instance, and save predictions.")
    parser.add_argument("--config", required=True, help="Model and optional dataset configuration JSON.")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--image", help="Single input image.")
    inputs.add_argument("--annotation", help="Ordered JSON/JSONL/TSV/CSV records; otherwise use config datasets.")
    parser.add_argument("--question", help="Single-image question, or fallback for records without a question.")
    parser.add_argument("--dataset", help="Dataset name; defaults to the annotation filename stem.")
    parser.add_argument("--n", "--limit", dest="n", type=int, help="Fixed-stride instance count, default config n or 1000; not QEE size.")
    parser.add_argument("--image-root", help="Root directory for relative image paths.")
    parser.add_argument("--output", help="New JSONL prediction file for --annotation.")
    parser.add_argument("--output-dir", help="Output root for config datasets.")
    parser.add_argument("--reuse", action="store_true", help="Resume completed prediction rows using the same configuration, inputs, and worker count.")
    parser.add_argument("--device", default="cuda:0", help="Single-process CUDA device; torchrun uses LOCAL_RANK.")
    args = parser.parse_args(argv)
    if args.question is not None and not args.question.strip():
        parser.error("--question must not be empty")
    if args.image:
        if args.reuse:
            parser.error("--reuse applies to dataset prediction files only")
        if not args.question:
            parser.error("--image requires --question")
        if any(value is not None for value in (args.n, args.dataset, args.image_root, args.output, args.output_dir)):
            parser.error("Dataset selection/output options do not apply to --image")
    elif args.annotation:
        if not args.output or args.output_dir:
            parser.error("--annotation requires --output, not --output-dir")
    elif any(value is not None for value in (args.dataset, args.image_root, args.output)):
        parser.error("--dataset, --image-root and --output require --annotation")
    if args.n is not None and args.n <= 0:
        parser.error("--n must be positive")
    return args


def dataset_jobs(args, config):
    n = args.n if args.n is not None else config.get("n", 1000)
    if args.annotation:
        return [{"name": args.dataset or Path(args.annotation).stem, "annotation": args.annotation,
                 "image_root": args.image_root, "question": args.question, "n": n, "output": args.output}]
    datasets = config.get("datasets")
    if not datasets:
        raise ValueError("Supply --image, --annotation, or a datasets list in the configuration.")
    output_dir = Path(args.output_dir or config.get("output_dir", "outputs")).expanduser()
    jobs = []
    for dataset in datasets:
        name = str(dataset["name"])
        if Path(name).name != name or name in {".", ".."}:
            raise ValueError("Dataset names must be plain directory-safe names.")
        annotation = str(dataset.get("annotation", ""))
        if not annotation or "$" in annotation:
            raise ValueError(f"Set the data-root environment variable for {name}.")
        jobs.append({"name": name, "annotation": annotation, "image_root": dataset.get("image_root"),
                     "question": args.question or dataset.get("question"), "n": n,
                     "output": str(output_dir / f"{name}.jsonl")})
    if len({job['output'] for job in jobs}) != len(jobs):
        raise ValueError("Dataset names must be unique.")
    return jobs


def partition_instances(selected, rank=0, world_size=1):
    """Partition only AFTER global sampling; workers never share adapted weights."""
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("Invalid distributed rank/world size.")
    return [(index, *selected[index]) for index in range(rank, len(selected), world_size)]


def shard_path(output, rank):
    output = Path(output).expanduser()
    return output.parent / f"{output.name}.parts" / f"rank_{rank:02d}.jsonl"


def run_instances(model, selected, annotation, output, *, dataset, image_root=None, question=None, rank=0, world_size=1, reuse=False):
    """Call the complete QEE -> IEC -> CEC -> prediction pipeline per instance."""
    target = shard_path(output, rank) if world_size > 1 else Path(output).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    local = partition_instances(selected, rank, world_size)
    completed = []
    if reuse and target.exists():
        completed = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(completed) > len(local):
            raise ValueError("Saved predictions exceed this worker's selected inputs.")
        for saved, (selection_index, source_index, record) in zip(completed, local):
            expected = {"id": sample_id(record, source_index), "dataset": dataset,
                        "source_index": source_index, "selection_index": selection_index,
                        "question": build_question(record, fallback=question)}
            if any(saved.get(key) != value for key, value in expected.items()) or "prediction" not in saved:
                raise ValueError("Saved predictions do not match the selected inputs; use a new output path.")
    with target.open("a" if reuse else "x", encoding="utf-8") as handle:
        for local_index, (selection_index, source_index, record) in enumerate(local):
            if local_index < len(completed):
                continue
            prompt = build_question(record, fallback=question)
            image = load_image(record, annotation, image_root)
            prediction = model.predict(image, prompt)
            item = {"id": sample_id(record, source_index), "dataset": dataset,
                    "source_index": source_index, "selection_index": selection_index,
                    "question": prompt, "prediction": prediction}
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"rank {rank}: completed {local_index + 1}/{len(local)} (source index {source_index})", flush=True)
    print(f"Saved {len(local)} predictions to {target}", flush=True)


def merge_predictions(output, world_size, total, reuse=False):
    """Restore globally selected input order; merging does not score answers."""
    rows = []
    for rank in range(world_size):
        with shard_path(output, rank).open(encoding="utf-8") as handle:
            rows.extend(json.loads(line) for line in handle if line.strip())
    rows.sort(key=lambda row: row["selection_index"])
    if [row["selection_index"] for row in rows] != list(range(total)):
        raise ValueError("Prediction shards contain missing or duplicate selected instances.")
    destination = Path(output).expanduser()
    if reuse and destination.exists():
        existing = [json.loads(line) for line in destination.read_text(encoding="utf-8").splitlines() if line.strip()]
        if existing != rows:
            raise ValueError("Existing merged predictions disagree with the worker files.")
        return
    with destination.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Merged {total} predictions into {output}", flush=True)


def main():
    args = parse_args()
    config = load_config(args.config)
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if args.image and world_size > 1:
        raise ValueError("Use a single process for --image; torchrun distributes dataset instances.")
    jobs = [] if args.image else dataset_jobs(args, config)
    device = torch.device(f"cuda:{int(os.environ.get('LOCAL_RANK', '0'))}" if world_size > 1 else args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("VEC-TTA inference requires an available CUDA device.")
    torch.cuda.set_device(device)
    if world_size > 1:
        dist.init_process_group(backend="nccl")
    try:
        # One independent frozen backbone plus temporary adapter per worker, no DDP.
        model = VECTTA(config["model"], device=str(device))
        if args.image:
            with Image.open(Path(args.image).expanduser()) as source:
                image = source.convert("RGB").copy()
            print(model.predict(image, args.question))
            return
        for job in jobs:
            records = read_records(job["annotation"])
            selected = select_instances(records, n=job["n"], dataset=job["name"])
            output = Path(job["output"]).expanduser()
            if output.exists() and not args.reuse:
                raise FileExistsError(f"Choose a new output path; already exists: {output}")
            if rank == 0:
                rule = "all image-present instances" if is_hallubench(job["name"]) else f"fixed stride {max(1, len(records) // job['n'])}"
                print(f"{job['name']}: selected {len(selected)} of {len(records)} records ({rule}).", flush=True)
            run_instances(model, selected, job["annotation"], output, dataset=job["name"],
                          image_root=job["image_root"], question=job["question"], rank=rank, world_size=world_size, reuse=args.reuse)
            if world_size > 1:
                dist.barrier()
                if rank == 0:
                    merge_predictions(output, world_size, len(selected), reuse=args.reuse)
                dist.barrier()
    finally:
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
