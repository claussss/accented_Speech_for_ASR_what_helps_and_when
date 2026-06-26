#!/usr/bin/env python3
"""
Accent Adaptation V2: Decoder-only unfreezing for global accent adaptation.

Unfreezes the frame decoder (whole or selected blocks) for few-shot accent adaptation.
No tier modules (GAF/FiLM/PointwiseAdapter). Default: whole decoder unfrozen;
optional: unfreeze only specified blocks or submodules via block-level args.
"""

import argparse
import json
import logging
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader

# Add src to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from daft_exprt.data_loader import DaftExprtDataCollate, DaftExprtDataLoader
from daft_exprt.hparams import HyperParams
from daft_exprt.loss import DaftExprtLoss
from daft_exprt.model import DaftExprt


_logger = logging.getLogger(__name__)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def setup_logger():
    logging.basicConfig(
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO,
    )


def freeze_all(model):
    """Freeze all model parameters."""
    for param in model.parameters():
        param.requires_grad = False


def build_optimizer(model, base_lr):
    """Build optimizer for decoder params only (single group)."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters. Check unfreeze logic.")
    n_params = sum(p.numel() for p in trainable)
    _logger.info(f"Optimizer: {n_params} trainable params, lr={base_lr}")
    return Adam(trainable, lr=base_lr)


def _build_file_list(features_dir, list_path):
    npy_files = [
        f.replace(".npy", "")
        for f in os.listdir(features_dir)
        if f.endswith(".npy") and not f.endswith(".spk_emb.npy")
    ]
    if not npy_files:
        raise ValueError(f"No .npy files found in {features_dir}")
    with open(list_path, "w") as f:
        for fname in npy_files:
            # Use speaker_id=0 for dataloader (stats from --stats_path)
            f.write(f"{features_dir}|{fname}|0\n")
    return npy_files


def _load_prosody_stats_for_spk0(stats_path):
    """Load prosody stats from JSON and ensure 'spk 0' is available for the data loader.

    Accepts (a) full stats with 'spk 0' key, or (b) single-speaker format with top-level
    'energy' and 'pitch' (e.g. from compute_spk_stats_from_prosody.py).
    """
    with open(stats_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if "spk 0" in data:
        return data
    if "energy" in data and "pitch" in data:
        return {"spk 0": {"energy": data["energy"], "pitch": data["pitch"]}}
    raise ValueError(
        f"stats_path must be JSON with either 'spk 0' (energy/pitch) or top-level "
        f"'energy' and 'pitch'. Keys found: {list(data.keys())}"
    )


def _extract_accent_inputs(inputs):
    if len(inputs) == 12:
        (
            _,
            _,
            _,
            _,
            _,
            _,
            frames_energy,
            frames_pitch,
            mel_specs,
            output_lengths,
            _,
            _,
        ) = inputs
    else:
        _, _, _, _, _, _, frames_energy, frames_pitch, mel_specs, output_lengths, _ = (
            inputs
        )
    return frames_energy, frames_pitch, mel_specs, output_lengths


def _parse_block_spec(spec, num_blocks):
    """Parse a block spec like 'all', 'none', '0,1', or '2-3' into indices.

    Returns None for empty/unset spec (caller should fall through to 'unfreeze entire decoder').
    """
    if spec is None:
        return None
    spec = str(spec).strip().lower()
    if spec == "":
        return None
    if spec == "all":
        return list(range(num_blocks))
    if spec == "none":
        return []

    indices = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_str, end_str = part.split("-", 1)
            start = int(start_str)
            end = int(end_str)
            if start > end:
                start, end = end, start
            for idx in range(start, end + 1):
                indices.add(idx)
        else:
            indices.add(int(part))

    bad = [idx for idx in indices if idx < 0 or idx >= num_blocks]
    if bad:
        raise ValueError(f"Block indices out of range (0..{num_blocks-1}): {bad}")
    return sorted(indices)


def adapt_accent(args):
    setup_logger()
    set_seed(args.seed)

    _logger.info("=" * 60)
    _logger.info("Accent Adaptation V2 (decoder unfreeze only)")
    _logger.info("=" * 60)
    _logger.info(f"Learning Rate: {args.learning_rate}")
    _logger.info(f"Iterations: {args.iterations}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _logger.info(f"Device: {device}")

    # Load config
    with open(args.config_file, "r") as f:
        config = json.load(f)
    hparams = HyperParams(**config)

    # Find accent reference features
    accent_features_dir = os.path.join(args.accent_dir, "speaker_adapt")
    if not os.path.isdir(accent_features_dir):
        raise FileNotFoundError(f"Features directory not found: {accent_features_dir}")
    # Find reconstruction features (defaults to accent_dir if not provided)
    recon_dir = args.recon_dir if args.recon_dir else args.accent_dir
    recon_features_dir = os.path.join(recon_dir, "speaker_adapt")
    if not os.path.isdir(recon_features_dir):
        raise FileNotFoundError(
            f"Reconstruction features directory not found: {recon_features_dir}"
        )

    # Load checkpoint
    _logger.info(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    state_dict = checkpoint["state_dict"]

    # ECAPA only: checkpoint must have spk_projection (no spk_embedding)
    keys = list(state_dict.keys())
    if not any("spk_projection" in k for k in keys):
        raise ValueError(
            "Checkpoint must contain spk_projection (ECAPA external embeddings). "
            "This codebase uses ECAPA speaker embeddings only; lookup-table checkpoints are not supported."
        )

    # Force accent_encoder channels to 1024 to match checkpoint
    if "conv_channels" in hparams.accent_encoder:
        if hparams.accent_encoder["conv_channels"] != 1024:
            _logger.warning(
                "Forcing hparams.accent_encoder['conv_channels'] = 1024 to match checkpoint."
            )
            hparams.accent_encoder["conv_channels"] = 1024

    # Remove DataParallel prefix if present
    new_state_dict = {}
    for k, v in state_dict.items():
        key = k.replace("module.", "") if k.startswith("module.") else k
        new_state_dict[key] = v
    state_dict = new_state_dict

    # Load config from checkpoint if available
    if "config_params" in checkpoint:
        for k, v in checkpoint["config_params"].items():
            if hasattr(hparams, k):
                setattr(hparams, k, v)

    # Load prosody stats from stats_path AFTER checkpoint config_params (so stats_path always wins)
    if not args.stats_path or not os.path.isfile(args.stats_path):
        raise ValueError(
            "--stats_path is required and must point to a prosody stats JSON (e.g. from compute_spk_stats_from_prosody.py or trainings/<exp>/stats.json)"
        )
    _logger.info(f"Loading prosody stats from {args.stats_path}")
    hparams.stats = _load_prosody_stats_for_spk0(args.stats_path)

    # Create model in INFERENCE mode to ensure adaptation modules exist
    model = DaftExprt(hparams, is_training=False).to(device)

    # Drop any checkpoint tensors that don't match current model shapes
    model_state = model.state_dict()
    filtered_state_dict = {}
    for k, v in state_dict.items():
        if k in model_state and model_state[k].shape != v.shape:
            _logger.warning(
                f"Skipping {k} due to shape mismatch: "
                f"ckpt {tuple(v.shape)} vs model {tuple(model_state[k].shape)}"
            )
            continue
        filtered_state_dict[k] = v

    model.load_state_dict(filtered_state_dict, strict=False)
    _logger.info("Model loaded successfully (ECAPA speaker embeddings)")

    freeze_all(model)

    # Unfreeze decoder: default = whole decoder; if any block-level option set → freeze all, then unfreeze only specified parts
    block_spec = _parse_block_spec(
        args.unfreeze_decoder_blocks, len(model.frame_decoder.blocks)
    )
    use_custom = block_spec is not None or args.unfreeze_decoder_projection
    sub_ff = getattr(args, "unfreeze_decoder_blocks_ff_only", False)
    sub_att = getattr(args, "unfreeze_decoder_blocks_att_only", False)
    sub_convs = getattr(args, "unfreeze_decoder_blocks_convs_only", False)
    submodule_only = sub_ff or sub_att or sub_convs

    if use_custom:
        _logger.info("Unfreezing only specified frame_decoder parts (rest frozen)")
        if block_spec is not None:
            if submodule_only:
                if sub_ff:
                    _logger.info(
                        f"Unfreezing only feed_forward in blocks: {block_spec}"
                    )
                    for idx in block_spec:
                        for param in model.frame_decoder.blocks[
                            idx
                        ].feed_forward.parameters():
                            param.requires_grad = True
                elif sub_att:
                    _logger.info(f"Unfreezing only attention in blocks: {block_spec}")
                    for idx in block_spec:
                        for param in model.frame_decoder.blocks[
                            idx
                        ].attention.parameters():
                            param.requires_grad = True
                elif sub_convs:
                    _logger.info(
                        f"Unfreezing only feed_forward.convs in blocks: {block_spec}"
                    )
                    for idx in block_spec:
                        for param in model.frame_decoder.blocks[
                            idx
                        ].feed_forward.convs.parameters():
                            param.requires_grad = True
            else:
                _logger.info(f"Unfreezing frame_decoder blocks: {block_spec}")
                for idx in block_spec:
                    for param in model.frame_decoder.blocks[idx].parameters():
                        param.requires_grad = True
        if args.unfreeze_decoder_projection:
            _logger.info("Unfreezing frame_decoder projection")
            for param in model.frame_decoder.projection.parameters():
                param.requires_grad = True
    else:
        _logger.info("Unfreezing entire frame decoder")
        for param in model.frame_decoder.parameters():
            param.requires_grad = True

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    _logger.info(f"Total trainable parameters: {n_trainable}")

    # Detailed unfreeze diagnostics
    _proj_trainable = sum(
        p.numel()
        for p in model.frame_decoder.projection.parameters()
        if p.requires_grad
    )
    _proj_total = sum(p.numel() for p in model.frame_decoder.projection.parameters())
    _blocks_trainable = sum(
        p.numel()
        for b in model.frame_decoder.blocks
        for p in b.parameters()
        if p.requires_grad
    )
    _blocks_total = sum(
        p.numel() for b in model.frame_decoder.blocks for p in b.parameters()
    )
    _logger.info(
        f"  Decoder blocks: {_blocks_trainable}/{_blocks_total} params trainable"
    )
    _logger.info(
        f"  Decoder projection: {_proj_trainable}/{_proj_total} params trainable "
        f"({'UNFROZEN' if _proj_trainable > 0 else 'FROZEN'})"
    )

    # Set model to eval mode (disables dropout) but keep grad enabled
    model.eval()
    torch.set_grad_enabled(True)

    # Snapshot initial weights for L1 delta regularization (only trainable params)
    theta_0 = {}
    if args.lambda_delta_l1 > 0:
        for name, param in model.named_parameters():
            if param.requires_grad:
                theta_0[name] = param.data.clone()
        _logger.info(
            f"Saved {len(theta_0)} initial weight tensors for L1 delta penalty (λ={args.lambda_delta_l1})"
        )

    # Build data loaders (accent reference + reconstruction targets)
    accent_list_file = os.path.join(args.accent_dir, "adapt_file_list.txt")
    recon_list_file = os.path.join(recon_dir, "recon_file_list.txt")
    accent_npy_files = _build_file_list(accent_features_dir, accent_list_file)
    recon_npy_files = _build_file_list(recon_features_dir, recon_list_file)
    _logger.info(
        f"Found {len(accent_npy_files)} accent feature files in {accent_features_dir}"
    )
    _logger.info(
        f"Found {len(recon_npy_files)} recon feature files in {recon_features_dir}"
    )
    _logger.info(
        "Using speaker_id=0 with prosody stats from --stats_path; ECAPA spk_embs from batch"
    )

    # Setup data loaders
    hparams.training_files = recon_list_file
    accent_dataset = DaftExprtDataLoader(accent_list_file, hparams, shuffle=True)
    recon_dataset = DaftExprtDataLoader(recon_list_file, hparams, shuffle=True)
    collate_fn = DaftExprtDataCollate(hparams)
    accent_loader = DataLoader(
        accent_dataset,
        batch_size=len(accent_dataset),
        collate_fn=collate_fn,
        shuffle=True,
    )
    recon_loader = DataLoader(
        recon_dataset,
        batch_size=len(recon_dataset),
        collate_fn=collate_fn,
        shuffle=True,
    )

    _logger.info("Building optimizer...")
    optimizer = build_optimizer(model, args.learning_rate)

    # NOTE: stats-based random/mean embedding sampling has been intentionally disabled.
    # Override modes now inject zero embeddings directly.
    if args.embedding_stats_path:
        _logger.info(
            "--embedding_stats_path is ignored: embedding stats/sampling are disabled "
            "and override modes now use zero embeddings."
        )

    def get_zero_embedding(enabled, batch_size, emb_dim, device):
        if not enabled:
            return None
        return torch.zeros((batch_size, emb_dim), device=device)

    # Adaptation loss = mel L1 + mel L2 only; disable all other terms (checkpoint can overwrite these)
    # Save original post_mult_weight for model/config integrity; only zero it for the loss
    saved_post_mult_weight = hparams.post_mult_weight
    hparams.adversarial_weight = 0.0
    hparams.pitch_consistency_weight = 0.0
    hparams.pitch_predictor_path = ""
    hparams.post_mult_weight = 0.0
    hparams.energy_consistency_weight = 0.0
    criterion = DaftExprtLoss(device, hparams)
    # Restore post_mult_weight so saved config_params match the model's StyleAdapter
    hparams.post_mult_weight = saved_post_mult_weight

    override_spk = args.random_spk_emb or args.mean_spk_emb
    override_accent = args.random_accent_emb or args.mean_accent_emb
    fixed_target_spk = get_zero_embedding(
        override_spk, 1, model.hidden_embed_dim, device
    )
    fixed_target_accent = get_zero_embedding(
        override_accent, 1, model.hidden_embed_dim, device
    )

    _raw_spk_for_save = None
    spk_emb_wav_dir = getattr(args, "spk_emb_wav_dir", "") or ""
    if spk_emb_wav_dir and os.path.isdir(spk_emb_wav_dir):
        import torchaudio

        try:
            from speechbrain.inference.speaker import EncoderClassifier
        except ImportError:
            from speechbrain.pretrained import EncoderClassifier
        classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": device},
        )
        wav_files = sorted(f for f in os.listdir(spk_emb_wav_dir) if f.endswith(".wav"))
        if not wav_files:
            raise ValueError(
                f"No .wav files found in --spk_emb_wav_dir: {spk_emb_wav_dir}"
            )
        all_embs = []
        for wf in wav_files:
            sig, fs = torchaudio.load(os.path.join(spk_emb_wav_dir, wf))
            if fs != 16000:
                sig = torchaudio.functional.resample(sig, fs, 16000)
            emb = classifier.encode_batch(sig.to(device))
            all_embs.append(emb.squeeze().cpu().numpy())
        avg_emb = np.mean(np.array(all_embs), axis=0)
        raw_spk = torch.from_numpy(avg_emb).unsqueeze(0).to(device)
        raw_spk = torch.nn.functional.normalize(raw_spk, p=2, dim=-1)
        with torch.no_grad():
            fixed_target_spk = model.spk_projection(raw_spk)
        _raw_spk_for_save = raw_spk
        del classifier
        torch.cuda.empty_cache()
        _logger.info(
            f"Overriding spk_emb with average ECAPA from {len(wav_files)} wavs "
            f"(raw={avg_emb.shape[-1]}d -> projected={fixed_target_spk.shape[-1]}d)"
        )
    target_spk = None
    target_accent = None

    # Training loop
    _logger.info("Starting adaptation...")
    accent_iter = iter(accent_loader)
    for iteration in range(args.iterations):
        for recon_batch in recon_loader:
            optimizer.zero_grad()

            # Parse reconstruction batch (speaker_id from data is 0, used for normalization)
            inputs, targets = model.parse_batch(device, recon_batch)

            # Get accent batch (cycling if needed)
            try:
                accent_batch = next(accent_iter)
            except StopIteration:
                accent_iter = iter(accent_loader)
                accent_batch = next(accent_iter)

            accent_inputs, _ = model.parse_batch(device, accent_batch)
            frames_energy, frames_pitch, mel_specs, output_lengths = (
                _extract_accent_inputs(accent_inputs)
            )
            accent_emb = model.accent_encoder(
                frames_energy, frames_pitch, mel_specs, output_lengths
            )

            # Match batch sizes if they differ
            recon_batch_size = inputs[0].size(0)
            if accent_emb.size(0) != recon_batch_size:
                # _logger.warning(f"Accent batch size {accent_emb.size(0)} != recon {recon_batch_size}, repeating mean.")
                accent_emb = accent_emb.mean(dim=0, keepdim=True).repeat(
                    recon_batch_size, 1
                )

            # Override Accent Embedding if requested
            target_accent = None
            if fixed_target_accent is not None:
                target_accent = fixed_target_accent.repeat(recon_batch_size, 1)
                accent_emb = target_accent

            # Override Speaker Embedding if requested
            target_spk = None
            if fixed_target_spk is not None:
                target_spk = fixed_target_spk.repeat(recon_batch_size, 1)

            outputs = model(
                inputs, external_accent_emb=accent_emb, external_spk_emb=target_spk
            )
            last_inputs, last_accent_emb = inputs, accent_emb

            loss, loss_dict = criterion(outputs, targets, iteration=iteration)

            # L1 penalty on weight deltas (sparse adaptation)
            if args.lambda_delta_l1 > 0 and theta_0:
                delta_l1 = sum(
                    (param - theta_0[name]).abs().sum()
                    for name, param in model.named_parameters()
                    if name in theta_0
                )
                loss = loss + args.lambda_delta_l1 * delta_l1
            else:
                delta_l1 = torch.tensor(0.0)

            loss.backward()
            optimizer.step()

        if iteration % 10 == 0 or iteration == args.iterations - 1:
            delta_l1_val = delta_l1.item() if hasattr(delta_l1, "item") else delta_l1
            _logger.info(
                f"Iter {iteration:3d}: Loss={loss.item():.4f} | DeltaL1={delta_l1_val:.4f}"
            )

    # Memorized embeddings for synthesis (from last batch)
    # Save RAW ECAPA embedding (before projection) — inference() will project it
    if _raw_spk_for_save is not None:
        memorized_spk_emb = _raw_spk_for_save[0:1].detach().cpu()
    elif target_spk is not None:
        memorized_spk_emb = target_spk[0:1].detach().cpu()
    else:
        spk_embs = last_inputs[11]
        memorized_spk_emb = spk_embs[0:1].detach().cpu()
    if target_accent is not None:
        memorized_accent_emb = target_accent[0:1].detach().cpu()
    else:
        memorized_accent_emb = last_accent_emb[0:1].detach().cpu()

    output_path = os.path.join(args.accent_dir, f"{args.output_name}.pt")
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config_params": vars(hparams),
            "iterations": args.iterations,
            "learning_rate": args.learning_rate,
            "memorized_spk_emb": memorized_spk_emb,
            "memorized_accent_emb": memorized_accent_emb,
        },
        output_path,
    )
    _logger.info(f"Saved adapted model to {output_path}")

    # Save embeddings if overridden (random/mean) for backward compatibility
    embeddings_to_save = {}
    if target_spk is not None:
        embeddings_to_save["speaker_embedding"] = memorized_spk_emb
        _logger.info("Saving overridden speaker embedding.")
    if target_accent is not None:
        embeddings_to_save["accent_embedding"] = memorized_accent_emb
        _logger.info("Saving overridden accent embedding.")
    if embeddings_to_save:
        emb_output_path = os.path.join(
            args.accent_dir, f"{args.output_name}_embeddings.pt"
        )
        torch.save(embeddings_to_save, emb_output_path)
        _logger.info(f"Saved adaptation embeddings to {emb_output_path}")

    # Log completion
    _logger.info("=== Adaptation Complete ===")
    _logger.info(f"Final Loss: {loss.item():.4f}")

    _logger.info("Adaptation complete!")


def main():
    parser = argparse.ArgumentParser(
        description="Accent adaptation: decoder unfreeze only"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the base model checkpoint",
    )
    parser.add_argument(
        "--config_file", type=str, required=True, help="Path to config JSON file"
    )
    parser.add_argument(
        "--accent_dir",
        type=str,
        required=True,
        help="Directory containing accent reference data (with speaker_adapt/)",
    )
    parser.add_argument(
        "--recon_dir",
        type=str,
        default="",
        help="Directory containing recon targets (with speaker_adapt/). Defaults to accent_dir.",
    )
    parser.add_argument(
        "--output_name",
        type=str,
        required=True,
        help="Name for the output checkpoint (without .pt)",
    )
    parser.add_argument(
        "--learning_rate", type=float, default=0.01, help="Learning rate"
    )
    parser.add_argument(
        "--iterations", type=int, default=100, help="Number of adaptation iterations"
    )
    parser.add_argument(
        "--unfreeze_decoder_blocks",
        type=str,
        default="",
        help='If set: freeze entire decoder, then unfreeze only these blocks (e.g. "all", "none", "0,1", "2-3"). If unset: unfreeze entire decoder.',
    )
    parser.add_argument(
        "--unfreeze_decoder_projection",
        action="store_true",
        help="Unfreeze frame decoder projection (only when block-level options are used)",
    )
    parser.add_argument(
        "--unfreeze_decoder_blocks_ff_only",
        action="store_true",
        help="Within specified blocks, unfreeze only feed_forward",
    )
    parser.add_argument(
        "--unfreeze_decoder_blocks_att_only",
        action="store_true",
        help="Within specified blocks, unfreeze only attention",
    )
    parser.add_argument(
        "--unfreeze_decoder_blocks_convs_only",
        action="store_true",
        help="Within specified blocks, unfreeze only feed_forward.convs",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--lambda_delta_l1",
        type=float,
        default=0.0,
        help="L1 penalty on weight deltas from pretrained (0 = disabled)",
    )
    parser.add_argument(
        "--stats_path",
        type=str,
        required=True,
        help='Path to prosody stats JSON for normalization (e.g. from compute_spk_stats_from_prosody.py or trainings/<exp>/stats.json). Used as hparams.stats["spk 0"] for energy/pitch.',
    )
    parser.add_argument(
        "--embedding_stats_path",
        type=str,
        default="",
        help="Deprecated/ignored: embedding stats loading and sampling are disabled.",
    )
    parser.add_argument(
        "--random_spk_emb",
        action="store_true",
        help="Override speaker embedding with zeros.",
    )
    parser.add_argument(
        "--mean_spk_emb",
        action="store_true",
        help="Override speaker embedding with zeros (alias of --random_spk_emb).",
    )
    parser.add_argument(
        "--random_accent_emb",
        action="store_true",
        help="Override accent embedding with zeros.",
    )
    parser.add_argument(
        "--mean_accent_emb",
        action="store_true",
        help="Override accent embedding with zeros (alias of --random_accent_emb).",
    )
    parser.add_argument(
        "--spk_emb_wav_dir",
        type=str,
        default="",
        help="Override speaker embedding with average ECAPA from wavs in this directory. "
        "When set, replaces per-utterance .spk_emb.npy from the data loader.",
    )

    args = parser.parse_args()
    adapt_accent(args)


if __name__ == "__main__":
    main()
