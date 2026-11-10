import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader
import torch.optim as optim
from tqdm import tqdm
from rapidfuzz.distance import Levenshtein
from datasets.pickle_utils import load_samples
from datasets.stroke_dataset import (
    StrokeDataset,
    build_char2stroke,
    build_char_id_mapping,
    filter_valid_samples,
    load_stroke_file
)
from datasets.transforms import ResizeWithPadding
from datasets.generate_synthetic_samples import build_synthetic_samples, synthetic_charset
from models.image_to_feature_encoder import Image2FeatureEncoder
from models.feature_to_stroke_decoder import (
    FeatureToStrokeDecoder,
    generate_square_subsequent_mask
)
from models.supcon_loss import SupConLoss
from utils.confusable_pairs import build_train_confusable_pairs, summarize_confusable_pairs
from utils.samplers import OversampledRandomSampler, PKBatchSampler, MixedBatchSampler
from utils.experiment_helper import get_next_experiment_number, get_finetune_run_name
from utils.load_config import load_config
from utils.split import create_split, get_split_path
from utils.collate import collate_fn
from utils.constants import PAD, EOS, SOS, VOCAB_SIZE
import argparse
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
from torch.utils.tensorboard import SummaryWriter
import time
from datetime import datetime


def build_synthetic_pool(train_chars, val_chars, test_chars, char2stroke, char2id, synthetic_cfg):
    """
    Build the synthetic sample pool used for training.

    Two sources, selected by synthetic.prebuilt_file in configs/model.yaml:
    - prebuilt: load an already generated pool (list of {"tag_code", "image"}
      dicts, 2D numpy uint8) from the data/ folder, without regenerating it at
      every run
    - fonts: render the characters with the fonts listed in synthetic.fonts

    If synthetic.extra_stroke_file is set, the pool charset is extended with
    the characters of that file (minus val/test, minus strokes that are too
    long, minus characters with no glyph in the fonts): the extended maps
    (char2stroke_syn, char2id_syn) are then built to be used ONLY by the
    synthetic dataset. The ids of the real characters stay unchanged: the
    extra ids are appended at the end, to avoid breaking the correspondence
    with inference.py/baseline, which rebuild char2id from real data only.

    Returns (samples, meta, char2stroke_syn, char2id_syn, val_samples), where
    meta is saved in the checkpoint together with synthetic_config to track
    the provenance of the pool. val_samples are the synthetic samples of the
    val classes (held out from training, used for pretraining validation).
    """

    prebuilt_file = getattr(synthetic_cfg, "prebuilt_file", None)

    if prebuilt_file == "null" or prebuilt_file == "":
        prebuilt_file = None

    extra_stroke_file = getattr(synthetic_cfg, "extra_stroke_file", None)

    if extra_stroke_file == "null" or extra_stroke_file == "":
        extra_stroke_file = None

    charset = None
    char2stroke_syn = dict(char2stroke)
    char2id_syn = dict(char2id)

    if extra_stroke_file:
        charset = synthetic_charset(
            extra_stroke_file,
            val_chars,
            test_chars,
            synthetic_cfg.max_stroke_len,
            vars(synthetic_cfg.fonts),
        )

        extra_strokes = load_stroke_file(extra_stroke_file)
        for char in charset:
            char2stroke_syn[char] = extra_strokes[char]

        for char in sorted(set(charset) - set(char2id)):
            char2id_syn[char] = len(char2id_syn)

        # val classes are excluded from the training charset, but the
        # held-out validation dataset must be able to decode their strokes
        # (they can be missing from real data, e.g. HWDB without Gnt1.1)
        for char in sorted(set(val_chars) - set(char2id)):
            if char in extra_strokes:
                char2stroke_syn[char] = extra_strokes[char]
                char2id_syn[char] = len(char2id_syn)

        missing_train = sorted(set(train_chars) - set(charset))
        if missing_train:
            print(f"WARNING: {len(missing_train)} train chars missing from synthetic charset, "
                  f"first: {missing_train[:5]}")

        meta_extra = {"extra_stroke_file": extra_stroke_file, "charset_size": len(charset)}
    else:
        meta_extra = {}

    render_chars = charset if charset is not None else train_chars

    val_samples = []

    if prebuilt_file:
        pool = load_samples(os.path.basename(prebuilt_file))

        # Val classes are held out from the prebuilt pool training: the file
        # on disk stays complete (m-independent), the filter happens at runtime.
        if val_chars:
            val_samples = [s for s in pool if s["tag_code"] in val_chars]
            pool = [s for s in pool if s["tag_code"] not in val_chars]
            print(f"Synthetic val pool (held-out): {len(val_samples)} samples | "
                  f"{len(set(s['tag_code'] for s in val_samples))} classes")

        samples = pool
        meta = {
            "source": "prebuilt",
            "prebuilt_file": prebuilt_file,
            **meta_extra,
        }
    else:
        samples = build_synthetic_samples(
            render_chars,
            char2stroke_syn,
            vars(synthetic_cfg.fonts),
            synthetic_cfg.render_canvas_size
        )
        meta = {
            "source": "fonts",
            "fonts": list(vars(synthetic_cfg.fonts).keys()),
            **meta_extra,
        }

    pool_chars = set(s["tag_code"] for s in samples)

    # mandatory sanity check: no leakage towards val/test
    assert pool_chars.isdisjoint(val_chars), "Leakage: synthetic characters in val_chars"
    assert pool_chars.isdisjoint(test_chars), "Leakage: synthetic characters in test_chars"

    if charset is not None:
        missing = sorted(set(charset) - pool_chars)
        extra = sorted(pool_chars - set(charset))
        assert not missing and not extra, (
            f"Prebuilt pool does not match synthetic.extra_stroke_file charset "
            f"({len(missing)} missing, {len(extra)} unexpected, first missing: {missing[:5]}). "
            f"Regenerate it with: python -m datasets.generate_synthetic_samples"
        )

    print(f"Synthetic source: {meta['source']} | "
          f"pool: {len(samples)} samples | {len(pool_chars)} chars | "
          f"char2id_syn: {len(char2id_syn)} classes")

    return samples, meta, char2stroke_syn, char2id_syn, val_samples


def build_decoder_sequences(strokes):

    sos = torch.full((strokes.size(0), 1), SOS, dtype=torch.long, device=strokes.device)

    decoder_input = torch.cat([sos, strokes[:, :-1]], dim=1)

    target = strokes

    return decoder_input, target


def write_log_line(log_file, message):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_file.write(f"[{timestamp}] {message}\n")
    log_file.flush()


def format_duration(seconds):
    seconds = int(seconds)
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}h {minutes:02d}m {secs:02d}s"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", type=str, default=None,
                         help="Path to the checkpoint to resume training from")
    parser.add_argument("--init-weights-from", type=str, default=None,
                         help="Path to a pretrained checkpoint for fine-tuning (overrides training_source.init_weights_from in model.yaml)")
    parser.add_argument("--train-mode", type=str, default=None,
                         choices=["real", "synthetic", "mixed"],
                         help="Override training_source.mode (real | synthetic | mixed)")
    parser.add_argument("--temperature", type=float, default=None,
                         help="Override temperature per contrastive loss")
    parser.add_argument("--lambda-weight", type=float, default=None,
                         help="Override lambda_weight per contrastive loss")
    parser.add_argument("--hard-negative-fraction", type=float, default=None,
                         help="Override hard_negative_fraction per contrastive loss")
    parser.add_argument("--max-edit-distance", type=int, default=None,
                         help="Override max_edit_distance per contrastive loss")
    parser.add_argument("--num-epochs", type=int, default=None,
                         help="Override the number of training epochs")
    parser.add_argument("--finetune-lr-scale", type=float, default=None,
                         help="Override training_source.finetune_lr_scale (only used when fine-tuning)")
    parser.add_argument("--finetune-lr", type=float, default=None,
                         help="Override training_source.finetune_lr: absolute learning rate used when fine-tuning "
                              "(overrides optimizer.peak_lr)")
    parser.add_argument("--checkpoint-dir", type=str, default=".",
                         help="Directory in which to save checkpoints")
    parser.add_argument("--split-mode", type=str, default=None,
                         choices=["random", "paper"],
                         help="Override split.mode in configs/data.yaml (random | paper)")
    parser.add_argument("--split-m", type=int, default=None,
                         help="Override split.paper.m in configs/data.yaml (only used in paper mode)")
    parser.add_argument("--val-ratio", type=float, default=None,
                         help="Override split.val_ratio in configs/data.yaml (validation is "
                              "independent of the split mode; 0 = no validation set)")
    parser.add_argument("--run-name", type=str, default=None,
                         help="Name of the run, used for the TensorBoard dir in runs/ and for "
                              "the checkpoint file names. Default: auto-numbered from runs/ as "
                              "experiment<N>")
    return parser.parse_args()


def apply_overrides(args, cfg_model, contrastive_cfg):
    if args.num_epochs is not None:
        cfg_model.training.num_epochs = args.num_epochs
    if args.finetune_lr_scale is not None:
        training_source_cfg = getattr(cfg_model, "training_source", None)
        if training_source_cfg is not None:
            training_source_cfg.finetune_lr_scale = args.finetune_lr_scale
    if args.finetune_lr is not None:
        training_source_cfg = getattr(cfg_model, "training_source", None)
        if training_source_cfg is not None:
            training_source_cfg.finetune_lr = args.finetune_lr
    if contrastive_cfg is not None:
        if args.temperature is not None:
            contrastive_cfg.temperature = args.temperature
        if args.lambda_weight is not None:
            contrastive_cfg.lambda_weight = args.lambda_weight
        if args.hard_negative_fraction is not None:
            contrastive_cfg.hard_negative_fraction = args.hard_negative_fraction
        if args.max_edit_distance is not None:
            contrastive_cfg.max_edit_distance = args.max_edit_distance


def train():
    args = parse_args()

    cfg_data = load_config("configs/data.yaml")
    cfg_model = load_config("configs/model.yaml")

    seed = cfg_data.split.seed
    img_size = cfg_data.data.img_size

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    samples = load_samples()

    char2stroke = build_char2stroke(samples)
    char2id, _ = build_char_id_mapping(char2stroke)
    valid_samples = filter_valid_samples(samples, char2stroke)

    # CLI overrides for the split: applied before get_split_path(),
    # so paper experiments (mode/m) don't require editing the yaml
    if args.split_mode is not None:
        cfg_data.split.mode = args.split_mode
    if args.split_m is not None:
        if cfg_data.split.mode != "paper":
            raise ValueError("--split-m requires --split-mode paper")
        cfg_data.split.paper.m = args.split_m

    # val_ratio is unique for both split modes: the paper/random choice
    # defines the class zones, validation is orthogonal
    # (--val-ratio 0 = no val set, e.g. fine-tuning of the paper protocol)
    if args.val_ratio is not None:
        cfg_data.split.val_ratio = args.val_ratio

    split_path = get_split_path(cfg_data)

    split_val_ratio = cfg_data.split.val_ratio

    train_chars, val_chars, test_chars = create_split(
        valid_samples,
        split_path,
        train_ratio=cfg_data.split.train_ratio,
        val_ratio=split_val_ratio,
        seed=seed,
        mode=cfg_data.split.mode,
        m=getattr(cfg_data.split.paper, "m", None) if cfg_data.split.mode == "paper" else None,
        test_size=cfg_data.split.paper.test_size if cfg_data.split.mode == "paper" else 1000,
    )

    train_samples = [
        s for s in valid_samples
        if s["tag_code"] in train_chars
    ]

    val_samples = [
        s for s in valid_samples
        if s["tag_code"] in val_chars
    ]

    train_transform = ResizeWithPadding.get_transform(img_size=img_size, augment=True)
    val_transform = ResizeWithPadding.get_transform(img_size=img_size, augment=False)

    train_dataset = StrokeDataset(train_samples, char2id, char2stroke, train_transform)

    val_dataset = StrokeDataset(val_samples, char2id, char2stroke, val_transform)

    cuda_kwargs = {'pin_memory': True} if device.type == 'cuda' else {}

    # ------------------------------------------------------------------
    # Contrastive learning config (section "contrastive" in model.yaml)
    # ------------------------------------------------------------------
    contrastive_cfg = getattr(cfg_model, "contrastive", None)
    contrastive_enabled = bool(getattr(contrastive_cfg, "enabled", False)) if contrastive_cfg else False

    synthetic_cfg = getattr(cfg_model, "synthetic", None)
    synthetic_enabled = bool(getattr(synthetic_cfg, "enabled", False)) if synthetic_cfg else False

    training_source_cfg = getattr(cfg_model, "training_source", None)
    train_mode = getattr(training_source_cfg, "mode", "real") if training_source_cfg else "real"
    init_weights_from = getattr(training_source_cfg, "init_weights_from", None) if training_source_cfg else None

    if init_weights_from == "null" or init_weights_from == "":
        init_weights_from = None

    if args.init_weights_from is not None:
        init_weights_from = args.init_weights_from
        if init_weights_from == "null" or init_weights_from == "":
            init_weights_from = None

    if args.train_mode is not None:
        train_mode = args.train_mode

    # CLI overrides (used by Optuna tuning)
    apply_overrides(args, cfg_model, contrastive_cfg)

    if contrastive_enabled:
        print("\n===== CONTRASTIVE LEARNING (SupCon) ACTIVE =====")

        confusable_pairs = build_train_confusable_pairs(
            char2stroke,
            train_chars,
            max_edit_distance=contrastive_cfg.max_edit_distance,
        )
        summarize_confusable_pairs(confusable_pairs)

        train_batch_sampler = PKBatchSampler(
            train_samples,
            char2id,
            confusable_pairs,
            P=contrastive_cfg.P,
            K=contrastive_cfg.K,
            hard_negative_fraction=contrastive_cfg.hard_negative_fraction,
            seed=seed,
        )

        print(f"P={contrastive_cfg.P}, K={contrastive_cfg.K} "
              f"-> effective batch_size = {contrastive_cfg.P * contrastive_cfg.K}")
        print(f"Batches per epoch: {len(train_batch_sampler)}")

        train_loader = DataLoader(
            train_dataset,
            batch_sampler=train_batch_sampler,
            collate_fn=collate_fn,
            num_workers=4,
            **cuda_kwargs
        )

        supcon_loss_fn = SupConLoss(temperature=contrastive_cfg.temperature)
        lambda_weight = contrastive_cfg.lambda_weight

    elif train_mode == "mixed":

        # val classes stay out of the training pool (held out); mixed mode
        # validation uses the shared real val_dataset.
        # The fifth value (synthetic val pool) is ignored.
        synthetic_samples, synthetic_meta, char2stroke_syn, char2id_syn, _ = build_synthetic_pool(
            train_chars, val_chars, test_chars, char2stroke, char2id, synthetic_cfg
        )

        synthetic_transform = ResizeWithPadding.get_synthetic_transform(
            img_size=img_size
        )

        synthetic_dataset = StrokeDataset(
            synthetic_samples,
            char2id_syn,
            char2stroke_syn,
            transform=synthetic_transform
        )
    
        print(f"\n===== SYNTHETIC DATA MIXING ACTIVE =====")
        print(f"Synthetic source     : {synthetic_meta['source']}")
        print(f"Synthetic pool       : {len(synthetic_samples)} samples")
        print(f"Synthetic classes    : {len(char2id_syn)}")
        print(f"Synthetic ratio     : {synthetic_cfg.ratio}")
    
        combined_dataset = ConcatDataset([train_dataset, synthetic_dataset])

        train_sampler = MixedBatchSampler(
            real_len=len(train_dataset),
            synthetic_len=len(synthetic_dataset),
            batch_size=cfg_model.training.batch_size,
            synthetic_ratio=synthetic_cfg.ratio,
            seed=seed,
        )

        train_loader = DataLoader(
            combined_dataset,
            batch_sampler=train_sampler,
            collate_fn=collate_fn,
            num_workers=4,
            **cuda_kwargs
        )

        supcon_loss_fn = None
        lambda_weight = 0.0

    elif train_mode == "synthetic":
        synthetic_samples, synthetic_meta, char2stroke_syn, char2id_syn, synthetic_val = build_synthetic_pool(
            train_chars, val_chars, test_chars, char2stroke, char2id, synthetic_cfg
        )

        synthetic_transform = ResizeWithPadding.get_synthetic_transform(
            img_size
        )
        active_dataset = StrokeDataset(synthetic_samples, char2id_syn, char2stroke_syn, synthetic_transform)

        # Synthetic held-out validation: samples of the val classes, never
        # seen during training. Deterministic transform (same pipeline as the
        # real val, without synthetic augmentation).
        if synthetic_val:
            val_dataset = StrokeDataset(
                synthetic_val,
                char2id_syn,
                char2stroke_syn,
                val_transform,
            )
            print(f"Synthetic held-out validation: {len(val_dataset)} samples | "
                  f"{len(set(s['tag_code'] for s in synthetic_val))} classes")

        train_sampler = OversampledRandomSampler(
            dataset_len=len(active_dataset),
            samples_per_epoch=synthetic_cfg.samples_per_epoch,
            seed=seed
        )

        train_loader = DataLoader(
            active_dataset, 
            batch_size=cfg_model.training.batch_size,
            sampler=train_sampler,
            collate_fn=collate_fn, 
            num_workers=4, 
            **cuda_kwargs
        )
        supcon_loss_fn = None
        lambda_weight = 0.0
        print(f"\n===== PHASE A: PRETRAINING ON SYNTHETIC ONLY =====")
        print(f"Characters: {len(set(s['tag_code'] for s in synthetic_samples))} | "
              f"Base samples: {len(synthetic_samples)}")

    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=cfg_model.training.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=4,
            **cuda_kwargs
        )
        supcon_loss_fn = None
        lambda_weight = 0.0

    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg_model.training.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4,
        **cuda_kwargs
    )

    # Split without a validation set (val_ratio=0, e.g. paper fine-tuning):
    # validation is skipped and the checkpoint is saved at every epoch,
    # because there is no model selection criterion.
    has_val = len(val_dataset) > 0
    if not has_val:
        print("WARNING: no validation samples -> checkpoint saved at every epoch")

    encoder = Image2FeatureEncoder().to(device)

    decoder_kwargs = vars(cfg_model.decoder)
    decoder_kwargs["img_size"] = img_size
    decoder = FeatureToStrokeDecoder(**decoder_kwargs).to(device)

    print("\n===== DECODER CONFIG =====")
    for key, value in decoder_kwargs.items():
        print(f"{key:20s}: {value}")

    criterion = nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=cfg_model.training.label_smoothing)

    PEAK_LR = cfg_model.optimizer.peak_lr
    effective_lr = PEAK_LR
    if init_weights_from:
        finetune_lr = getattr(training_source_cfg, "finetune_lr", None)
        if finetune_lr:
            effective_lr = finetune_lr
        elif getattr(training_source_cfg, "finetune_lr_scale", None):
            effective_lr = PEAK_LR * training_source_cfg.finetune_lr_scale
    PEAK_LR = effective_lr
    if init_weights_from:
        print(f"Fine-tuning effective LR: {PEAK_LR}")
    WARMUP_STEPS = cfg_model.optimizer.warmup_steps

    optimizer = optim.AdamW(
        list(encoder.parameters()) +
        list(decoder.parameters()),
        lr=PEAK_LR,
        weight_decay=cfg_model.optimizer.weight_decay
    )

    def lr_lambda(step):
        step = max(step, 1)
        if step < WARMUP_STEPS:
            return step / WARMUP_STEPS
        return (WARMUP_STEPS / step) ** 0.5

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    start_epoch = 0
    best_val = float("inf")
    global_step = 0

    if init_weights_from:
        print(f"\n===== FINE-TUNING: loading weights from {init_weights_from} (fresh optimizer/scheduler) =====")
        pretrain_checkpoint = torch.load(init_weights_from, map_location=device, weights_only=True)
        encoder.load_state_dict(pretrain_checkpoint["encoder"])
        decoder.load_state_dict(pretrain_checkpoint["decoder"])

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)

        encoder.load_state_dict(checkpoint["encoder"])
        decoder.load_state_dict(checkpoint["decoder"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])

        start_epoch = checkpoint["epoch"]
        best_val = checkpoint["best_val_cer"]
        global_step = checkpoint.get("global_step", 0)

        print(f"Resuming from {args.resume} (epoch {start_epoch}, best CER: {best_val:.4f})")

    if args.resume and init_weights_from:
        raise ValueError(
            "--resume and init_weights_from (CLI or training_source.init_weights_from in yaml) are mutually exclusive: "
            "the former resumes an interrupted run with the same training state, "
            "the latter starts fine-tuning with a fresh state."
        )

    # Run name priority: explicit --run-name > derivation from
    # init_weights_from (experiment{P}_ft{K}, per-parent counter) >
    # global flat counter (experiment{N}).
    if args.run_name:
        experiment_name = args.run_name
    elif init_weights_from:
        experiment_name = get_finetune_run_name(init_weights_from)
        print(f"Fine-tuning run name (derived from {init_weights_from}): {experiment_name}")
    else:
        experiment_num = get_next_experiment_number()
        experiment_name = f"experiment{experiment_num}"

    print(f"Run name: {experiment_name}")

    writer = SummaryWriter(log_dir=f"runs/{experiment_name}")

    os.makedirs("results", exist_ok=True)
    train_start_time = time.time()
    train_log_file = open(os.path.join("results", "training.log"), "a")
    write_log_line(train_log_file, f"Training started ({experiment_name}, device: {device})")

    num_epochs = cfg_model.training.num_epochs

    for epoch in range(start_epoch, num_epochs):

        encoder.train()
        decoder.train()

        if train_mode in ("mixed", "synthetic"):
            train_sampler.set_epoch(epoch)

        total_loss = 0
        total_seq_loss = 0
        total_contrastive_loss = 0

        for images, strokes, char_ids in tqdm(train_loader, desc=f"Train {epoch+1}/{num_epochs}"):
            images = images.to(device)
            strokes = strokes.to(device)
            char_ids = char_ids.to(device)

            decoder_input, target = build_decoder_sequences(strokes)
            optimizer.zero_grad()
            features = encoder(images)

            # generating mask
            T = decoder_input.size(1)
            tgt_mask = generate_square_subsequent_mask(T).to(device)

            logits = decoder(
                decoder_input,
                features,
                tgt_mask=tgt_mask
            )
            seq_loss = criterion(
                logits.reshape(-1, VOCAB_SIZE),
                target.reshape(-1)
            )

            if contrastive_enabled:
                pooled_features = features.mean(dim=[2, 3])
                contrastive_loss = supcon_loss_fn(pooled_features, char_ids)
                loss = seq_loss + lambda_weight * contrastive_loss
                total_contrastive_loss += contrastive_loss.item()
            else:
                loss = seq_loss

            loss.backward()
            optimizer.step()
            scheduler.step()

            writer.add_scalar("LR", scheduler.get_last_lr()[0], global_step)
            writer.add_scalar("Loss/Train_Sequence", seq_loss.item(), global_step)
            if contrastive_enabled:
                writer.add_scalar("Loss/Train_Contrastive", contrastive_loss.item(), global_step)
                writer.add_scalar("Loss/Train_Total", loss.item(), global_step)

            global_step += 1
            total_loss += loss.item()
            total_seq_loss += seq_loss.item()

        avg_loss = total_loss / len(train_loader)
        avg_seq_loss = total_seq_loss / len(train_loader)

        writer.add_scalar("Loss/Train", avg_loss, epoch)

        if contrastive_enabled:
            avg_contrastive_loss = total_contrastive_loss / len(train_loader)
            print(f"  Train Seq Loss: {avg_seq_loss:.4f} | "
                  f"Train Contrastive Loss: {avg_contrastive_loss:.4f} | "
                  f"lambda: {lambda_weight}")
            write_log_line(
                train_log_file,
                f"  Train Seq Loss: {avg_seq_loss:.4f} | "
                f"Train Contrastive Loss: {avg_contrastive_loss:.4f} | "
                f"lambda: {lambda_weight}",
            )

        # Validation set (skipped if the split has no val set)

        encoder.eval()
        decoder.eval()

        avg_val_cer = None

        if has_val:

            val_loss = 0
            total_val_edits = 0
            total_val_tokens = 0
            total_correct_sequences = 0
            total_samples = 0

            with torch.no_grad():

                for images, strokes, _ in tqdm(val_loader, desc=f"Val {epoch+1}/{num_epochs}", leave=False):

                    images = images.to(device)
                    strokes = strokes.to(device)

                    decoder_input, target = build_decoder_sequences(strokes)
                    features = encoder(images)
                    T = decoder_input.size(1)
                    tgt_mask = generate_square_subsequent_mask(T).to(device)

                    logits = decoder(
                        decoder_input,
                        features,
                        tgt_mask
                    )

                    loss = criterion(
                        logits.reshape(-1, VOCAB_SIZE),
                        target.reshape(-1)
                    )

                    val_loss += loss.item()

                    pred_sequences = decoder.generate(features, max_len=cfg_model.decoder.max_len)

                    for i in range(len(pred_sequences)):
                        pred_seq = pred_sequences[i]

                        true_seq = strokes[i].tolist()
                        if PAD in true_seq:
                            true_seq = true_seq[:true_seq.index(PAD)]
                        if EOS in true_seq:
                            true_seq = true_seq[:true_seq.index(EOS)]
                        if SOS in true_seq:
                            true_seq = [t for t in true_seq if t != SOS]

                        ed = Levenshtein.distance(pred_seq, true_seq)
                        total_val_edits += ed
                        total_val_tokens += max(len(true_seq), 1)

                        if pred_seq == true_seq:
                            total_correct_sequences += 1
                        total_samples += 1

            avg_val_loss = val_loss / len(val_loader)
            avg_val_seq_acc = total_correct_sequences / total_samples
            avg_val_cer = total_val_edits / total_val_tokens

            print(f"Epoch {epoch+1} | Train Loss: {avg_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Real SeqAcc: {avg_val_seq_acc:.4f} | Real ValCER: {avg_val_cer:.4f}")
            print(f"[OPTUNA_EPOCH] {epoch+1} val_cer={avg_val_cer:.6f}")

            write_log_line(
                train_log_file,
                f"Epoch {epoch+1} | Train Loss: {avg_loss:.4f} | Val Loss: {avg_val_loss:.4f} "
                f"| Real SeqAcc: {avg_val_seq_acc:.4f} | Real ValCER: {avg_val_cer:.4f}",
            )

            writer.add_scalar("Loss/Validation", avg_val_loss, epoch)
            writer.add_scalar("Accuracy/Sequence", avg_val_seq_acc, epoch)
            writer.add_scalar("CER", avg_val_cer, epoch)

        else:
            print(f"Epoch {epoch+1} | Train Loss: {avg_loss:.4f} | (no val set)")

            write_log_line(
                train_log_file,
                f"Epoch {epoch+1} | Train Loss: {avg_loss:.4f} | (no val set)",
            )

        if avg_val_cer is None or avg_val_cer < best_val:
            if avg_val_cer is not None:
                best_val = avg_val_cer

            print(f"--> Saving checkpoint...")

            write_log_line(train_log_file, "--> Saving checkpoint...")

            os.makedirs(args.checkpoint_dir, exist_ok=True)

            checkpoint_dict = {
                "encoder": encoder.state_dict(),
                "decoder": decoder.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "char2id": char2id,
                "epoch": epoch + 1,
                "best_val_cer": best_val,
                "decoder_config": decoder_kwargs,
                "global_step": global_step,
            }

            checkpoint_dict["training_source"] = {
                "mode": train_mode,
                "init_weights_from": init_weights_from,
                "finetune_lr": getattr(training_source_cfg, "finetune_lr", None) if training_source_cfg else None,
                "finetune_lr_scale": getattr(training_source_cfg, "finetune_lr_scale", None) if training_source_cfg else None,
            }

            if contrastive_enabled:
                checkpoint_dict["contrastive_config"] = {
                    "temperature": contrastive_cfg.temperature,
                    "lambda_weight": contrastive_cfg.lambda_weight,
                    "P": contrastive_cfg.P,
                    "K": contrastive_cfg.K,
                    "hard_negative_fraction": contrastive_cfg.hard_negative_fraction,
                    "max_edit_distance": contrastive_cfg.max_edit_distance,
                }

            if train_mode == "mixed" or train_mode == "synthetic":
                checkpoint_dict["synthetic_config"] = {
                    **synthetic_meta,
                    "ratio": synthetic_cfg.ratio,
                    "n_synthetic_chars": len(
                        set(s["tag_code"] for s in synthetic_samples)
                    ),
                    "render_canvas_size": synthetic_cfg.render_canvas_size,
                }

            torch.save(checkpoint_dict, os.path.join(args.checkpoint_dir, f"{experiment_name}_epoch{epoch+1}.pt"))
        else:
            print(f"--> CER did not improve ({avg_val_cer:.4f} >= {best_val:.4f}), checkpoint not saved.")
            write_log_line(
                train_log_file,
                f"--> CER did not improve ({avg_val_cer:.4f} >= {best_val:.4f}), checkpoint not saved.",
            )

    writer.close()

    write_log_line(
        train_log_file,
        f"Training finished - total duration: {format_duration(time.time() - train_start_time)}",
    )
    train_log_file.close()


if __name__ == "__main__":
    train()
