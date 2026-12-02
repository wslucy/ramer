"""Run the pinned E1 router with the full-data RAMER MechPair trainer components."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from e1_h5_data import BioDataset, asset_readiness, custom_collate_fn
from e1_router import DualAxisResidueRouter


ROOT = Path(__file__).resolve().parent
RAMER = ROOT.parent / "RAMER"
sys.path.insert(0, str(RAMER))
import train_mechpair_cluster as base


UPSTREAM_COMMIT = "65385d1c2d6d13fd1f3ff4bf40cb55337d7758b9"
FORMAT = "ramer-e1-dual-axis-v1"
METRICS = (*base.LOSS_NAMES, "route", "gate_spread", "support_fraction")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save_dir", type=Path)
    parser.add_argument("--json_file", type=Path, default=RAMER / "data/uniprot_20W_struct_seq_reaction_121_without_new392.json")
    parser.add_argument("--rhea_smiles_file", type=Path, default=RAMER / "data/updated_rhea-reaction-smiles.json")
    parser.add_argument("--graph_embedding_path", type=Path, default=RAMER / "data/gearnet_embedding.h5")
    parser.add_argument("--residue_embedding_path", type=Path, default=ROOT.parent / "GearNet/data/node_features")
    parser.add_argument("--experiment", choices=("e1",), default="e1")
    parser.add_argument("--selector", choices=("mlp",), default="mlp")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--sampler_seed", type=int, default=0)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--embed_dim", type=int, default=1024)
    parser.add_argument("--repr_dim", type=int, default=512)
    parser.add_argument("--topk_residues", type=int, default=24)
    parser.add_argument("--base_lr", type=float, default=1e-4)
    parser.add_argument("--reaction_lr", type=float, default=1e-4)
    parser.add_argument("--temperature_lr", type=float, default=2e-5)
    parser.add_argument("--global_weight", type=float, default=1.0)
    parser.add_argument("--local_weight", type=float, default=0.5)
    parser.add_argument("--struct_weight", type=float, default=0.3)
    parser.add_argument("--export_weight", type=float, default=0.5)
    parser.add_argument("--val_ratio", type=float, choices=(0.0,), default=0.0)
    parser.add_argument("--route_weight", type=float, default=0.1)
    parser.add_argument("--route_scale", type=float, default=0.25)
    parser.add_argument("--router_mode", choices=("gated", "uniform"), default="gated")
    parser.add_argument("--enable_cluster_eval", action="store_true")
    parser.add_argument("--cluster_eval_every", type=int, default=1)
    parser.add_argument("--cluster_eval_name", default="PRICE-149")
    parser.add_argument("--cluster_eval_json", type=Path, default=ROOT / "evaluation_data/Price-149.json")
    parser.add_argument("--cluster_eval_truth_csv", type=Path, default=ROOT / "evaluation_data/price.csv")
    parser.add_argument("--check_only", action="store_true")
    parser.add_argument("--max_train_steps", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--export_checkpoint", type=Path)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--export_json", type=Path)
    inputs.add_argument("--export_fasta", type=Path)
    parser.add_argument("--export_h5", type=Path)
    parser.add_argument("--export_batch_size", type=int, default=20)
    args = parser.parse_args()
    export_inputs = args.export_json or args.export_fasta or args.export_h5
    if args.export_checkpoint:
        if not ((args.export_json or args.export_fasta) and args.export_h5) or args.check_only:
            parser.error("Export requires one sequence input and --export_h5")
    elif export_inputs:
        parser.error("Export requires --export_checkpoint")
    elif not args.save_dir and not args.check_only:
        parser.error("Training requires --save_dir")
    positive = (args.epochs, args.embed_dim, args.repr_dim, args.topk_residues, args.cluster_eval_every,
                args.export_batch_size, args.base_lr, args.reaction_lr, args.temperature_lr)
    weights = (args.global_weight, args.local_weight, args.struct_weight, args.export_weight,
               args.route_weight, args.route_scale)
    if (args.batch_size < 2 or min(positive) <= 0 or not np.isfinite((*positive, *weights)).all()
            or min(weights) < 0 or args.embed_dim % 2
            or (args.max_train_steps is not None and args.max_train_steps < 1)):
        parser.error("Invalid batch, model dimensions, rates or epoch settings")
    for name, value in vars(args).items():
        if isinstance(value, Path):
            setattr(args, name, value.resolve())
    return args


def encoder_class():
    return base.load_encoder("Data2seq_v2_cluster", RAMER / "dec")


def amp_dtype(precision):
    return torch.bfloat16 if precision == "bf16" else None


class E1Model(base.MechPairModel):
    def __init__(self, encoder, args):
        super().__init__(encoder, args)
        with torch.random.fork_rng(devices=[]):
            self.router = DualAxisResidueRouter(args.embed_dim, args.route_scale, args.router_mode)
        self.route_weight = args.route_weight

    def forward(self, batch, dtype=None):
        residues = batch["gearnet_residue_embedding"]
        with torch.autocast(residues.device.type, dtype=dtype, enabled=dtype is not None):
            seq_all, seq_mask = self.protein_encoder(batch["protein_sequence"])
            struct_all, struct_mask = self.struct_res_encoder(residues, batch["gearnet_residue_mask"])
            reaction = self.reaction_encoder(batch["reaction_smiles"])
            seq_res, struct_res, mask = base.align_residue_modalities(seq_all, seq_mask, struct_all, struct_mask)
            paired = self.mech_head(seq_res, struct_res, mask, reaction["global"])
            routed = self.router(seq_all, seq_mask)

        with torch.no_grad():
            self.criterion.temperature.clamp_(min=0.3)
        seq_local = paired["z_local_seq"].float()
        target = paired["z_func_rxn"].float()
        global_loss = base.symmetric_nce(self.criterion, paired["z_func_seq"], target)
        local_loss = base.symmetric_nce(self.criterion, seq_local, target)
        struct_loss = 1.0 - F.cosine_similarity(
            F.normalize(seq_local, dim=-1), F.normalize(paired["z_local_struct"].float(), dim=-1), dim=-1,
        ).mean()
        export_loss = base.symmetric_nce(self.criterion, paired["z_protein"], target)
        base_losses = (global_loss, local_loss, struct_loss, export_loss)
        route_loss = base.symmetric_nce(self.criterion, routed["projected"], target.detach())
        total = sum(weight * loss for weight, loss in zip(self.loss_weights, base_losses))
        total += self.route_weight * route_loss
        return (total, *base_losses, route_loss, routed["gate_spread"].detach(), routed["support_fraction"].detach())


class RoutedSequenceEncoder(nn.Module):
    def __init__(self, encoder, router):
        super().__init__()
        self.encoder = encoder
        self.router = router

    def forward(self, sequences):
        residues, mask = self.encoder(sequences)
        vector = self.router(residues, mask)["embedding"]
        return vector.unsqueeze(1), mask.any(dim=1, keepdim=True)


def read_sequence_json(path):
    records = json.loads(path.read_text(encoding="utf-8"))
    ids, sequences = [], []
    if not isinstance(records, list):
        raise ValueError(f"Expected sequence records in {path}")
    for index, record in enumerate(records, 1):
        identifier = record.get("id") or record.get("primaryAccession") or record.get("protein_id") or record.get("Entry")
        sequence = record.get("protein_sequence") or record.get("sequence")
        if not isinstance(identifier, str) or not isinstance(sequence, str):
            raise ValueError(f"Missing ID or sequence at record {index} in {path}")
        ids.append(identifier)
        sequences.append(sequence)
    base._validate_sequence_inputs(ids, sequences)
    return ids, sequences


def read_price(args):
    dataset = args.cluster_eval_name.upper()
    if dataset != "PRICE-149":
        raise ValueError("Per-epoch clustering uses PRICE-149")
    ids, sequences = read_sequence_json(args.cluster_eval_json)
    labels = base.read_truth(base.DEFAULT_TRUTH)[dataset]
    if len(ids) != 149 or set(ids) != set(labels):
        raise ValueError("PRICE-149 sequence IDs differ from the benchmark truth")
    return ids, sequences, {dataset: labels}


def dataset_config(args, coverage, world_size):
    fields = ("seed", "sampler_seed", "precision", "gradient_checkpointing", "batch_size", "embed_dim", "repr_dim",
              "topk_residues", "base_lr", "reaction_lr", "temperature_lr", "global_weight", "local_weight", "struct_weight",
              "export_weight", "route_weight", "route_scale", "router_mode")
    paths = (args.json_file, args.rhea_smiles_file, args.graph_embedding_path, args.residue_embedding_path / "manifest.json")
    return {
        **{name: getattr(args, name) for name in fields}, "world_size": world_size, "train_rows": 267_386,
        "frozen_bf16": args.precision == "bf16", "source_commit": UPSTREAM_COMMIT,
        "data_files": {str(path): [path.stat().st_size, path.stat().st_mtime_ns] for path in paths},
        "gear_manifest_sha256": hashlib.sha256(paths[-1].read_bytes()).hexdigest(),
        "training_coverage": coverage,
    }


def save_checkpoints(output_dir, epoch, model, optimizer, config, model_spec, protein_spec):
    protein = base.compact_payload(model.protein_encoder, protein_spec)
    deployment = {
        "format": FORMAT, "epoch": epoch, "config": config,
        "encoder_delta": protein["state"], "encoder_base_sha256": protein["base_sha256"],
        "router": {name: value.detach().cpu() for name, value in model.router.state_dict().items()},
        "representation": "sequence-only full-mask mean plus residue-gated functional channel residual",
    }
    filename = f"e1_deploy_epoch_{epoch:03d}.pt"
    with tempfile.TemporaryDirectory(dir=output_dir, prefix=".checkpoint-") as directory:
        staged = Path(directory)
        base._write_checkpoint(staged / filename, deployment)
        base._write_checkpoint(staged / "latest_training.pt", {
            "epoch": epoch, "config": config, "model": base.compact_payload(model, model_spec),
            "optimizer": optimizer.state_dict(),
        })
        (staged / filename).replace(output_dir / filename)
        (staged / "latest_training.pt").replace(output_dir / "latest_training.pt")


def smoke_batches(dataset, args, device):
    from mechpair_batch20_preflight import input_shapes, select_batches

    payload = [None]

    def select():
        shapes = input_shapes(dataset.data, dataset.rhea_smiles_mapping)
        cases = select_batches(shapes, args.seed, args.sampler_seed, dataset.data, batch_size=args.batch_size)
        by_name = {case["name"]: case for case in cases}
        order = ("representative_1", "concentrated_long_proteins", "scheduled_molecule_attention")
        selected = [by_name[name] for name in order]
        for case in selected:
            print(f"E1 smoke {case['name']}: longest sequence {case['max_sequence_length']}, "
                  f"{case['molecule_count']} molecules up to {case['max_molecule_tokens']} tokens", flush=True)
        payload[0] = [case["indices"] for case in selected]

    base.on_rank_zero(select, device)
    dist.broadcast_object_list(payload, src=0, device=device)
    return payload[0]


def train(args, dataset, coverage, device):
    rank, world = dist.get_rank(), dist.get_world_size()
    output_dir = args.save_dir
    latest = output_dir / "latest_training.pt"
    config = dataset_config(args, coverage, world)

    def setup():
        output_dir.mkdir(parents=True, exist_ok=True)
        if (latest.exists() or any(output_dir.glob("e1_deploy_epoch_*.pt"))) and args.resume != latest:
            raise FileExistsError(f"Choose a new run directory or resume from {latest}")
        (output_dir / "config.json").write_text(json.dumps(config, indent=2, allow_nan=False) + "\n")

    base.on_rank_zero(setup, device)
    dtype = amp_dtype(args.precision)
    base.seed_everything(args.seed)
    model = E1Model(encoder_class(), args).to(device)
    if args.gradient_checkpointing:
        model.protein_encoder.encoder.model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    if dtype is not None:
        base.cast_frozen_parameters(model, dtype)
    optimizer = base.build_optimizer(model, args)
    optimizer.add_param_group({"params": list(model.router.parameters()), "lr": args.base_lr})
    start = 0
    if args.resume:
        saved = base.read_checkpoint(args.resume)
        if saved["config"] != config or not 0 <= saved["epoch"] < args.epochs:
            raise ValueError("The resume checkpoint must match this E1 configuration and an unfinished epoch")
        base.load_compact_state(model, saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start = saved["epoch"]
        del saved

    ddp = DistributedDataParallel(model, device_ids=[device.index], find_unused_parameters=True)
    sampler = DistributedSampler(dataset, shuffle=True, seed=args.sampler_seed, drop_last=False)
    batches = (smoke_batches(dataset, args, device) if args.max_train_steps is not None
               else base.KeepAllBatchSampler(sampler, args.batch_size))
    loader = DataLoader(dataset, batch_sampler=batches, collate_fn=custom_collate_fn, pin_memory=True)
    protein_spec = model_spec = cluster_data = None

    def initialize_results():
        nonlocal protein_spec, model_spec, cluster_data
        if args.max_train_steps is None:
            protein_spec = base.make_compact_spec(model.protein_encoder)
            model_spec = base.make_compact_spec(model)
        if args.enable_cluster_eval:
            cluster_data = read_price(args)
        print(f"E1 ready on {world} GPUs, {args.precision}, batch {args.batch_size} per GPU, "
              f"{len(dataset):,} train rows and {len(loader)} steps per epoch", flush=True)

    base.on_rank_zero(initialize_results, device)
    steps = 0
    epoch_limit = args.epochs
    if args.max_train_steps is not None:
        epoch_limit = start + (args.max_train_steps + len(loader) - 1) // len(loader)
    for epoch in range(start, epoch_limit):
        base.seed_everything(args.seed + epoch * world + rank)
        sampler.set_epoch(epoch)
        ddp.train()
        totals = torch.zeros(len(METRICS), device=device)
        for within_epoch, batch in enumerate(loader, 1):
            try:
                for key in ("gearnet_residue_embedding", "gearnet_residue_mask"):
                    batch[key] = batch[key].to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                losses = ddp(batch, dtype)
                losses[0].backward()
                optimizer.step()
            except torch.cuda.OutOfMemoryError as exc:
                base.record_batch_oom(output_dir, rank, epoch + 1, within_epoch, args.batch_size, exc)
                raise
            steps += 1
            values = torch.stack([value.detach() for value in losses])
            totals += values
            if steps == 1 or steps % 50 == 0 or args.max_train_steps is not None:
                dist.all_reduce(values, op=dist.ReduceOp.AVG)
                if not torch.isfinite(values).all().item():
                    raise FloatingPointError(f"Non-finite E1 metrics at epoch {epoch + 1}, step {within_epoch}")
                if rank == 0:
                    print(f"E1 epoch {epoch + 1} step {within_epoch}/{len(loader)} "
                          f"loss={values[0].item():.6f} route={values[5].item():.6f} "
                          f"peak_allocated={torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB", flush=True)
            if steps == args.max_train_steps:
                if rank == 0:
                    print(f"E1 smoke completed {steps} optimizer updates", flush=True)
                return
        if args.max_train_steps is not None:
            continue
        dist.all_reduce(totals, op=dist.ReduceOp.AVG)
        if not torch.isfinite(totals).all().item():
            raise FloatingPointError(f"Non-finite epoch averages in epoch {epoch + 1}")

        def complete_epoch():
            number = epoch + 1
            save_checkpoints(output_dir, number, model, optimizer, config, model_spec, protein_spec)
            metrics = dict(zip(METRICS, (totals / len(loader)).tolist()))
            with (output_dir / "training_history.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"epoch": number, **metrics}, allow_nan=False) + "\n")
            print(f"Saved E1 epoch {number}: {json.dumps(metrics)}", flush=True)
            if cluster_data and number % args.cluster_eval_every == 0:
                ids, sequences, truth = cluster_data
                routed_encoder = RoutedSequenceEncoder(model.protein_encoder, model.router)
                vectors = base.embed_sequences(routed_encoder, ids, sequences, device, args.batch_size, dtype)
                rows = base.clustering_rows(ids, vectors, truth, (1, 2, 3, 4), base.SCHEDULE_SEEDS, 10)
                with (output_dir / "price149_clustering.jsonl").open("a", encoding="utf-8") as stream:
                    stream.writelines(json.dumps({"epoch": number, **row}, allow_nan=False) + "\n" for row in rows)
                print(f"Recorded routed E1 PRICE-149 clustering at epoch {number}", flush=True)

        base.on_rank_zero(complete_epoch, device)
    if rank == 0:
        print(f"Completed all {args.epochs} E1 epochs", flush=True)


def export(args):
    base.check_weights(protein_only=True)
    checkpoint = base.read_checkpoint(args.export_checkpoint)
    if checkpoint.get("format") != FORMAT or "encoder_base_sha256" not in checkpoint:
        raise ValueError("Expected a full-data E1 deployment checkpoint with its router")
    config = checkpoint["config"]
    dtype = amp_dtype(config["precision"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base.seed_everything(config["seed"])
    protein = encoder_class()("protein-sequence", embed_dim=config["embed_dim"]).to(device)
    if dtype is not None:
        base.cast_frozen_parameters(protein, dtype)
    state = checkpoint["encoder_delta"]
    base.load_compact_state(protein, {
        "format": base.COMPACT_CHECKPOINT_FORMAT, "save_keys": tuple(sorted(state)),
        "base_sha256": checkpoint["encoder_base_sha256"], "state": state,
    })
    router = DualAxisResidueRouter(config["embed_dim"], config["route_scale"], config["router_mode"]).to(device)
    router.load_state_dict(checkpoint["router"], strict=True)
    ids, sequences = (read_sequence_json(args.export_json) if args.export_json else base.read_fasta(args.export_fasta))
    vectors = base.embed_sequences(RoutedSequenceEncoder(protein, router), ids, sequences, device,
                                   args.export_batch_size, dtype)
    if args.export_h5.exists():
        raise FileExistsError(f"Choose a new export path: {args.export_h5}")
    base.write_embedding_h5(args.export_h5, ids, vectors)
    print(f"Exported {len(ids):,} routed E1 sequence vectors from epoch {checkpoint['epoch']} to {args.export_h5}")


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    args = arguments()
    if args.export_checkpoint:
        export(args)
        return
    base.check_weights()
    dataset = BioDataset(args.json_file, args.rhea_smiles_file, args.graph_embedding_path, args.residue_embedding_path)
    coverage = asset_readiness(dataset)
    if args.check_only:
        encoder_class()
        if args.enable_cluster_eval:
            read_price(args)
        print(json.dumps(coverage, ensure_ascii=False), flush=True)
        return
    device = base.init_dist(args.precision)
    try:
        train(args, dataset, coverage, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()