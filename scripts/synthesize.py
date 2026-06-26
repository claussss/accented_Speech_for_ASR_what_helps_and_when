import argparse
import ast
import json
import logging
import os
import random
import sys
import time

import librosa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchaudio

from shutil import rmtree

FILE_ROOT = os.path.dirname(os.path.realpath(__file__))
PROJECT_ROOT = os.path.dirname(FILE_ROOT)
os.environ['PYTHONPATH'] = os.path.join(PROJECT_ROOT, 'src')
sys.path.append(os.path.join(PROJECT_ROOT, 'src'))

from daft_exprt.generate import generate_mel_specs, prepare_sentences_for_inference
from daft_exprt.extract_features import (
    extract_energy as compute_energy_frames,
    extract_pitch,
    extract_energy,
    mel_spectrogram_HiFi,
    rescale_wav_to_float32,
)
from daft_exprt.hparams import HyperParams
from daft_exprt.model import DaftExprt
from daft_exprt.utils import get_nb_jobs


_logger = logging.getLogger(__name__)

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(1234)


'''
    Script example that showcases how to generate with Daft-Exprt
    using a target sentence, a target speaker, and a target prosody
'''


def _looks_like_split_arrays(payload):
    if not (isinstance(payload, (list, tuple)) and len(payload) == 4):
        return False
    lengths = []
    for arr in payload:
        if not isinstance(arr, (list, tuple)):
            return False
        lengths.append(len(arr))
    return len(set(lengths)) == 1


def _coerce_split_arrays_to_tuples(payload, line_idx):
    if not _looks_like_split_arrays(payload):
        return None
    symbols, durations, pitch, energy = payload
    if len(symbols) == 0:
        raise ValueError(f'Line {line_idx}: Empty symbol list.')
    if not (len(symbols) == len(durations) == len(pitch) == len(energy)):
        raise ValueError(f'Line {line_idx}: Arrays must share the same length.')
    return list(zip(symbols, durations, pitch, energy))


def parse_symbol_prosody_file(prosody_file, hparams):
    '''Load symbol-level prosody tuples saved by extract_symbol_prosody.py'''
    assert os.path.isfile(prosody_file), f'There is no such file {prosody_file}'
    sentences, file_names, external_prosody = [], [], []
    with open(prosody_file, 'r', encoding='utf-8') as f:
        for line_idx, raw_line in enumerate(f, 1):
            line = raw_line.strip()
            if not line or line.startswith('#'):
                continue
            source_hint, payload = None, line
            if '|' in line:
                maybe_source, remainder = line.split('|', 1)
                trimmed = remainder.lstrip()
                if trimmed.startswith('[') or trimmed.startswith('('):
                    source_hint = maybe_source.strip()
                    payload = trimmed
            try:
                parsed_payload = ast.literal_eval(payload)
            except (SyntaxError, ValueError):
                raise ValueError(f'Line {line_idx}: Unable to parse symbol prosody tuples.')
            tuples = None
            if isinstance(parsed_payload, (list, tuple)):
                if parsed_payload and all(
                    isinstance(entry, (list, tuple)) and len(entry) == 4 for entry in parsed_payload
                ):
                    tuples = parsed_payload
                else:
                    tuples = _coerce_split_arrays_to_tuples(parsed_payload, line_idx)
            if tuples is None:
                raise ValueError(f'Line {line_idx}: Expected a list of tuples.')
            symbols, durations, pitch, energy = [], [], [], []
            for entry in tuples:
                if not (isinstance(entry, (list, tuple)) and len(entry) == 4):
                    raise ValueError(f'Line {line_idx}: Each tuple must be (symbol, duration, pitch, energy).')
                symbol, dur, pitch_val, energy_val = entry
                symbol = str(symbol)
                if symbol not in hparams.symbols:
                    raise ValueError(f'Line {line_idx}: Symbol "{symbol}" is not part of the configured symbol set.')
                symbols.append(symbol)
                durations.append(int(dur))
                pitch.append(float(pitch_val))
                energy.append(float(energy_val))
            if len(symbols) == 0:
                raise ValueError(f'Line {line_idx}: Empty symbol list.')
            if source_hint:
                base_name = os.path.splitext(os.path.basename(source_hint))[0]
            else:
                base_name = f'symbol_prosody_line{len(file_names)}'
            sentences.append(list(symbols))
            file_names.append(base_name)
            external_prosody.append({
                'symbols': list(symbols),
                'durations_frames': durations,
                'pitch': pitch,
                'energy': energy
            })
    if len(sentences) == 0:
        raise ValueError(f'File "{prosody_file}" does not contain any symbol prosody entries.')
    return sentences, file_names, external_prosody


def _load_output_names_from_manifest(manifest_path, expected_len):
    names = []
    with open(manifest_path, 'r', encoding='utf-8') as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            audio_path = line.split('|', 1)[0].strip()
            name = os.path.splitext(os.path.basename(audio_path))[0]
            if not name:
                raise ValueError(f'Invalid audio path in manifest line: "{line}"')
            names.append(name)
    if len(names) != expected_len:
        raise ValueError(
            f'Output names manifest "{manifest_path}" has {len(names)} entries but expected {expected_len}.'
        )
    if len(set(names)) != len(names):
        raise ValueError(
            f'Output names manifest "{manifest_path}" contains duplicate basenames. '
            'Names must be unique to avoid overwriting outputs.'
        )
    return names


def prepare_symbol_prosody_inputs(prosody_file, output_dir, hparams, output_names_manifest=''):
    '''Reset output directory and load symbol-level prosody inputs'''
    if os.path.exists(output_dir):
        rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=False) # External prosody is the one from symbol_prosody_file
    sentences, file_names, external_prosody = parse_symbol_prosody_file(prosody_file, hparams)
    if output_names_manifest:
        file_names = _load_output_names_from_manifest(output_names_manifest, len(file_names))
    if len(set(file_names)) != len(file_names):
        raise ValueError(
            'Duplicate output base names detected in symbol prosody inputs. '
            'Provide unique source hints or use --output_names_manifest.'
        )
    with open(os.path.join(output_dir, 'sentences_to_generate.txt'), 'w', encoding='utf-8') as f:
        for file_name, tokens in zip(file_names, sentences):
            text = ' '.join(tokens)
            f.write(f'{file_name}|{text}\n')
    return sentences, file_names, external_prosody


def _load_manifest(path, expected_len, split_text=False):
    refs = []
    with open(path, 'r', encoding='utf-8') as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            if split_text and '|' in line:
                line = line.split('|', 1)[0]
            refs.append(os.path.abspath(line))
    if expected_len is not None and len(refs) != expected_len:
        raise ValueError(f'Manifest "{path}" has {len(refs)} entries but expected {expected_len}.')
    for ref in refs:
        if not os.path.isfile(ref):
            raise FileNotFoundError(f'Audio "{ref}" listed in {path} does not exist.')
    return refs


def _sanitize_ref_path(path):
    abs_path = os.path.abspath(path)
    marker = os.sep + 'datasets' + os.sep
    if marker in abs_path:
        abs_path = abs_path.split(marker, 1)[1]
    for ch in ['/', '\\', ':']:
        abs_path = abs_path.replace(ch, '_')
    return abs_path


def _load_speaker_stats(stats_path):
    with open(stats_path, 'r', encoding='utf-8') as f:
        stats = json.load(f)
    for key in ('pitch', 'energy'):
        if key not in stats or 'mean' not in stats[key] or 'std' not in stats[key]:
            raise ValueError(f'Stats file "{stats_path}" is missing "{key}.mean"/"{key}.std".')
        if stats[key]['std'] == 0:
            raise ValueError(f'Stats file "{stats_path}" has zero std for "{key}".')
    return stats


def synthesize(args, dur_factor=None, energy_factor=None, pitch_factor=None,
               pitch_transform=None, get_time_perf=False):
    ''' Generate with DaftExprt. Requires symbol_prosody_file, new_speaker_stats; speaker/accent from dirs or checkpoint. '''
    if not getattr(args, 'new_speaker_stats', None) or (args.new_speaker_stats or '').strip() == '':
        raise ValueError(
            "new_speaker_stats is required. Provide --new_speaker_stats (path to JSON or directory of .wav to compute stats)."
        )
    checkpoint_dict = torch.load(args.checkpoint, map_location=f'cuda:{0}')
    hparams = HyperParams(verbose=False, **checkpoint_dict['config_params'])
    # load model
    device = torch.device(f'cuda:{0}' if torch.cuda.is_available() else 'cpu')
    torch.cuda.set_device(0)
    model = DaftExprt(hparams, is_training=False).to(device)
    state_dict = {k.replace('module.', ''): v for k, v in checkpoint_dict['state_dict'].items()}
    model.load_state_dict(state_dict, strict=False)

    sentences, file_names, external_prosody = prepare_symbol_prosody_inputs(
        args.symbol_prosody_file, args.output_dir, hparams,
        output_names_manifest=getattr(args, 'output_names_manifest', '') or ''
    )

    # update hparams with new speaker stats
    external_embeddings = None

    # Speaker embedding: from dir or from checkpoint
    spk_emb_dir = getattr(args, 'spk_emb_audios_dir', None) or ''
    if spk_emb_dir and os.path.isdir(spk_emb_dir):
         _logger.info(f"Computing speaker embedding from directory: {spk_emb_dir}")
         try:
             from speechbrain.inference.speaker import EncoderClassifier
         except ImportError:
             from speechbrain.pretrained import EncoderClassifier

         # Load Classifier
         try:
             classifier = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": device})
         except Exception as e:
             _logger.error(f"Failed to load ECAPA model: {e}")
             raise e

         wav_files = [os.path.join(spk_emb_dir, f) for f in os.listdir(spk_emb_dir) if f.endswith('.wav')]
         if not wav_files:
             raise ValueError(f"No .wav files found in {spk_emb_dir}")

         all_embs = []
         for wav_path in wav_files:
             # Load Audio
             signal, fs = torchaudio.load(wav_path)

             # Resample for ECAPA if needed (16k)
             if fs != 16000:
                 resampler = torchaudio.transforms.Resample(orig_freq=fs, new_freq=16000)
                 signal_16k = resampler(signal)
             else:
                 signal_16k = signal

             emb = classifier.encode_batch(signal_16k.to(device))
             all_embs.append(emb.squeeze().cpu().numpy())

         # Average Embedding
         avg_emb = np.mean(np.array(all_embs), axis=0) # (192,)
         external_embeddings = torch.from_numpy(avg_emb).unsqueeze(0).to(device) # (1, 192)

    if args.new_speaker_stats:
        if os.path.isdir(args.new_speaker_stats):
             _logger.info(f"Computing stats from directory: {args.new_speaker_stats}")

             wav_files = [os.path.join(args.new_speaker_stats, f) for f in os.listdir(args.new_speaker_stats) if f.endswith('.wav')]
             if not wav_files:
                 raise ValueError(f"No .wav files found in {args.new_speaker_stats}")

             # Compute Stats
             all_pitch = []
             all_energy = []

             for wav_path in wav_files:
                 signal, fs = torchaudio.load(wav_path)
                 wav_np = signal.squeeze().numpy()

                 try:
                     p = extract_pitch(wav_np, fs, hparams)
                     e = extract_energy(wav_np, fs, hparams)

                     all_pitch.extend(p[p > 0])
                     all_energy.extend(e[e > 0])
                 except Exception as err:
                     _logger.warning(f"Feature extraction failed for {wav_path}: {err}")

             # Avg Stats
             if len(all_pitch) > 0:
                 p_mean = float(np.mean(all_pitch))
                 p_std = float(np.std(all_pitch))
             else:
                 p_mean, p_std = 0.0, 1.0

             if len(all_energy) > 0:
                 e_mean = float(np.mean(all_energy))
                 e_std = float(np.std(all_energy))
             else:
                 e_mean, e_std = 0.0, 1.0

             # Format into hparams.stats structure
             if not hasattr(hparams, 'stats'):
                 hparams.stats = {}
             hparams.stats['spk 0'] = {
                 'pitch': {'mean': p_mean, 'std': p_std},
                 'energy': {'mean': e_mean, 'std': e_std}
             }

        elif os.path.isfile(args.new_speaker_stats):
             stats = _load_speaker_stats(args.new_speaker_stats)
             if not hasattr(hparams, 'stats'):
                 hparams.stats = {}
             hparams.stats['spk 0'] = stats
             _logger.info(f"Loaded speaker stats from file: {args.new_speaker_stats}")

    if getattr(args, 'prosody_source_stats', '') and os.path.isfile(args.prosody_source_stats):
        _src = _load_speaker_stats(args.prosody_source_stats)
        source_stats = _src
        _logger.info(f"Using prosody source stats from {args.prosody_source_stats} "
                     f"(pitch mean={_src['pitch']['mean']:.3f}, std={_src['pitch']['std']:.3f})")
    else:
        source_stats = hparams.stats.get('spk 0') if args.new_speaker_stats else None
    speaker_ids = [0 for _ in range(len(sentences))]

    from daft_exprt.vocoder import load_hifigan_vocoder
    device = next(model.parameters()).device
    vocoder = load_hifigan_vocoder(args.vocoder_checkpoint or None, device)
    if vocoder is None:
        raise ValueError(
            "HiFi-GAN vocoder required for synthesis. "
            "Provide --vocoder_checkpoint with path to a generator checkpoint, or set the default in load_hifigan_vocoder."
        )

    # add duration factors for each symbol in the sentence
    dur_factors = [] if dur_factor is not None else None
    energy_factors = [] if energy_factor is not None else None
    pitch_factors = [pitch_transform, []] if pitch_factor is not None else None
    for sentence in sentences:
        # count number of symbols in the sentence
        nb_symbols = 0
        for item in sentence:
            if isinstance(item, list):  # correspond to phonemes of a word
                nb_symbols += len(item)
            else:  # correspond to word boundaries
                nb_symbols += 1
        # append to lists
        if dur_factors is not None:
            dur_factors.append([dur_factor for _ in range(nb_symbols)])
        if energy_factors is not None:
            energy_factors.append([energy_factor for _ in range(nb_symbols)])
        if pitch_factors is not None:
            pitch_factors[1].append([pitch_factor for _ in range(nb_symbols)])

    # Accent embedding: from dir or from checkpoint
    external_accent_emb = None
    accent_emb_dir = getattr(args, 'accent_emb_audios_dir', None) or ''
    if accent_emb_dir and os.path.isdir(accent_emb_dir):
        _logger.info(f"Computing accent embedding from directory: {accent_emb_dir}")
        wav_files = [os.path.join(accent_emb_dir, f) for f in os.listdir(accent_emb_dir) if f.endswith('.wav')]
        if not wav_files:
            raise ValueError(f"No .wav files found in {accent_emb_dir}")

        # Extract features from each wav file and compute accent embedding
        all_accent_embs = []
        for wav_path in wav_files:
            wav, sr = librosa.load(wav_path, sr=hparams.sampling_rate)
            wav = rescale_wav_to_float32(wav)
            # Extract mel, pitch, energy
            mel = mel_spectrogram_HiFi(wav, hparams)
            pitch = extract_pitch(wav, sr, hparams)
            energy = compute_energy_frames(np.exp(mel))
            # Align lengths
            min_len = min(len(pitch), len(energy), mel.shape[1])
            pitch, energy, mel = pitch[:min_len], energy[:min_len], mel[:, :min_len]
            # Convert to tensors
            pitch_t = torch.from_numpy(pitch).float().unsqueeze(0).to(device)  # (1, T)
            energy_t = torch.from_numpy(energy).float().unsqueeze(0).to(device)  # (1, T)
            mel_t = torch.from_numpy(mel).float().unsqueeze(0).to(device)  # (1, n_mels, T)
            length_t = torch.tensor([min_len], dtype=torch.long, device=device)
            # Extract accent embedding using model's accent encoder
            with torch.no_grad():
                if hasattr(model, 'accent_encoder') and model.accent_encoder is not None:
                    accent_emb = model.accent_encoder(energy_t, pitch_t, mel_t, length_t)
                    all_accent_embs.append(accent_emb.cpu())
                else:
                    _logger.warning("Model does not have accent_encoder, skipping accent embedding extraction.")
                    break

        if all_accent_embs:
            # Average all accent embeddings
            avg_accent_emb = torch.mean(torch.stack(all_accent_embs), dim=0)
            external_accent_emb = avg_accent_emb.to(device)  # (1, hidden_dim)
            _logger.info(f"Computed average accent embedding from {len(wav_files)} files. Shape: {external_accent_emb.shape}")

    # Resolve speaker embedding: explicit input -> checkpoint memorized -> zeros fallback.
    if external_embeddings is None:
        if 'memorized_spk_emb' in checkpoint_dict:
            _logger.info("Using memorized_spk_emb from checkpoint.")
            external_embeddings = checkpoint_dict['memorized_spk_emb'].to(device)
        else:
            ext_dim = getattr(hparams, 'external_emb_dim', 192)
            _logger.warning(
                "No speaker embedding provided and no memorized_spk_emb in checkpoint; "
                f"using zero speaker embedding of shape (1, {ext_dim})."
            )
            external_embeddings = torch.zeros((1, ext_dim), device=device)

    # Resolve accent/style embedding: explicit input -> checkpoint memorized -> zeros fallback.
    if external_accent_emb is None:
        if 'memorized_accent_emb' in checkpoint_dict:
            _logger.info("Using memorized_accent_emb from checkpoint.")
            external_accent_emb = checkpoint_dict['memorized_accent_emb'].to(device)
        else:
            hidden_dim = hparams.accent_encoder['hidden_embed_dim']
            _logger.warning(
                "No accent/style embedding provided and no memorized_accent_emb in checkpoint; "
                f"using zero accent embedding of shape (1, {hidden_dim})."
            )
            external_accent_emb = torch.zeros((1, hidden_dim), device=device)
    batch_ext_embs = external_embeddings.repeat(len(sentences), 1)
    batch_accent_embs = external_accent_emb.repeat(len(sentences), 1)

    n_jobs = get_nb_jobs(1)

    predictions = generate_mel_specs(model, sentences, file_names, speaker_ids, args.output_dir,
                       hparams, dur_factors, energy_factors, pitch_factors, args.batch_size,
                       n_jobs, get_time_perf, external_prosody, vocoder,
                       source_stats=source_stats,
                       alpha_dur=args.alpha_dur, alpha_pitch=args.alpha_pitch, alpha_energy=args.alpha_energy,
                       external_embeddings=batch_ext_embs, external_accent_emb=batch_accent_embs)
    compare_paths = None
    if args.plot_prosody_files_to_compare:
        compare_paths = _load_manifest(os.path.abspath(args.plot_prosody_files_to_compare), len(sentences), split_text=True)
    if compare_paths and predictions is not None:
        final_names = list(predictions.keys())
        try:
            _plot_prosody_curves(sentences, final_names, predictions, speaker_ids, args.output_dir, hparams,
                                 external_prosody, compare_paths)
        except Exception as exc:
            _logger.warning(f'Failed to plot prosody curves: {exc}')

    return file_names, speaker_ids


def pair_ref_and_generated(args, file_names, speaker_ids):
    '''Rename generated files to the selected final naming scheme.'''
    for idx, (file_name, speaker_id) in enumerate(zip(file_names, speaker_ids)):
        synthesized_file_name = f'{file_name}_spk_{speaker_id}'
        synthesized_audio = os.path.join(args.output_dir, f'{synthesized_file_name}.wav')
        if os.path.isfile(synthesized_audio):
            if getattr(args, 'legacy_index_names', False):
                final_name = f'{idx}_{synthesized_file_name}.wav'
            else:
                final_name = f'{file_name}.wav'
            os.rename(synthesized_audio, os.path.join(args.output_dir, final_name))


def _plot_prosody_curves(sentences, final_names, predictions, speaker_ids,
                         output_dir, hparams, external_prosody, compare_paths):
    """Plot frame-level and symbol-level prosody comparisons using compare_paths audio as reference."""
    for idx, file_name in enumerate(final_names):
        if idx >= len(compare_paths) or file_name not in predictions:
            continue
        mel_spec = predictions[file_name][4]
        energy_gen = compute_energy_frames(np.exp(mel_spec))
        comp_audio = compare_paths[idx]
        energy_ref, pitch_ref = _compute_reference_features_from_audio(comp_audio, hparams)
        wav_path = os.path.join(output_dir, f'{file_name}.wav')
        pitch_gen = None
        if os.path.isfile(wav_path):
            wav, _ = librosa.load(wav_path, sr=hparams.sampling_rate)
            wav = rescale_wav_to_float32(wav)
            pitch_gen = extract_pitch(wav, hparams.sampling_rate, hparams)
        if pitch_gen is None or energy_ref is None or pitch_ref is None:
            continue
        durations_int = np.asarray(predictions[file_name][1])
        flat_symbols = _flatten_sentence_tokens(sentences[idx])
        if len(flat_symbols) == 0:
            continue
        symbol_durations = durations_int[:len(flat_symbols)]
        _plot_frame_level(file_name, energy_gen, pitch_gen,
                          energy_ref, pitch_ref, output_dir)
        _plot_symbol_level(file_name, flat_symbols, symbol_durations,
                           external_prosody, idx, output_dir)


def _flatten_sentence_tokens(sentence):
    flat = []
    for token in sentence:
        if isinstance(token, list):
            flat.extend(token)
        else:
            flat.append(token)
    return flat


def _plot_frame_level(file_name, energy_gen, pitch_gen,
                      energy_ref, pitch_ref, output_dir):
    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    axes[0].plot(energy_gen, label='Generated')
    axes[0].plot(energy_ref, label='Reference')
    axes[0].set_title('Frame Energy')
    axes[0].legend()
    axes[1].plot(pitch_gen, label='Generated')
    axes[1].plot(pitch_ref, label='Reference')
    axes[1].set_title('Frame Pitch')
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f'{file_name}_frame_prosody.png'))
    plt.close(fig)


def _plot_symbol_level(file_name, flat_symbols, symbol_durations,
                       external_prosody, idx, output_dir):
    if external_prosody is None:
        return
    ext = external_prosody[idx]
    energy_vals = np.asarray(ext['energy'])
    pitch_vals = np.asarray(ext['pitch'])
    symbols = ext['symbols']
    if len(symbols) == 0:
        return
    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    axes[0].plot(energy_vals, label='External')
    axes[0].set_title('Symbol Energy')
    axes[1].plot(pitch_vals, label='External')
    axes[1].set_title('Symbol Pitch')
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f'{file_name}_symbol_prosody.png'))
    plt.close(fig)


def _compute_reference_features_from_audio(audio_path, hparams):
    """Extract energy and pitch from a wav file for comparison plots."""
    if not audio_path or not os.path.isfile(audio_path):
        return None, None
    try:
        wav, sr = librosa.load(audio_path, sr=hparams.sampling_rate)
        wav = rescale_wav_to_float32(wav)
        mel = mel_spectrogram_HiFi(wav, hparams)
        energy = compute_energy_frames(np.exp(mel))
        pitch = extract_pitch(wav, sr, hparams)
        return energy, pitch
    except Exception:
        return None, None


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='script to synthesize sentences with Daft-Exprt')

    parser.add_argument('-out', '--output_dir', type=str,
                        help='output dir to store synthesis outputs')
    parser.add_argument('-chk', '--checkpoint', type=str,
                        help='checkpoint path to use for synthesis')
    parser.add_argument('-spf', '--symbol_prosody_file', type=str, required=True,
                        help='file listing (symbol, duration, pitch, energy) tuples from extract_symbol_prosody.py')
    parser.add_argument('--output_names_manifest', type=str, default='',
                        help='Optional manifest (audio_path|text) used to name outputs by audio basename (e.g., arctic_a0001.wav). '
                             'Must have the same number of usable lines as --symbol_prosody_file.')
    parser.add_argument('--vocoder_checkpoint', type=str, default='',
                        help='optional path to a HiFi-GAN generator checkpoint (defaults to the universal model)')
    parser.add_argument('-bs', '--batch_size', type=int, default=50,
                        help='batch of sentences to process in parallel')
    parser.add_argument('--new_speaker_stats', type=str, required=True,
                        help='Path to JSON stats (mean/std) or directory of .wav to compute stats for the target speaker.')
    parser.add_argument('--prosody_source_stats', type=str, default='',
                        help='Path to JSON stats describing the distribution of prosody values being fed in '
                             '(e.g. CMU stats when using American prosody). When provided, pitch/energy '
                             'contours are mapped from the source range to the target speaker range before '
                             'z-normalisation. Critical for cross-gender adaptation.')
    parser.add_argument('--plot_prosody_files_to_compare', type=str, default='',
                        help='Path to a manifest (one audio path per line) whose files will be used for prosody comparison plots.')
    parser.add_argument('--alpha_dur', type=float, default=1.0,
                        help='Duration exaggeration factor (variance scaling). Default 1.0 (no change).')
    parser.add_argument('--alpha_pitch', type=float, default=1.0,
                        help='Pitch exaggeration factor (variance scaling). Default 1.0 (no change).')
    parser.add_argument('--alpha_energy', type=float, default=1.0,
                        help='Energy exaggeration factor (variance scaling). Default 1.0 (no change).')
    parser.add_argument('--spk_emb_audios_dir', type=str, default='',
                        help='Directory containing .wav files to compute average speaker embedding for zero-shot conditioning.')
    parser.add_argument('--accent_emb_audios_dir', type=str, default='',
                        help='Directory containing .wav files to compute average accent embedding for accent transfer.')
    parser.add_argument('--legacy_index_names', action='store_true',
                        help='Keep legacy output naming: <idx>_<base>_spk_<id>.wav. '
                             'By default outputs are renamed to <base>.wav.')

    args = parser.parse_args()

    # set logger config
    logging.basicConfig(
        handlers=[
            logging.StreamHandler(),
        ],
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        level=logging.INFO
    )

    file_names, speaker_ids = synthesize(args)
    pair_ref_and_generated(args, file_names, speaker_ids)
