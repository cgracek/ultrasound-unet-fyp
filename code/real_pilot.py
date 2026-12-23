"""Prepare and train a seven-label U-Net pilot on one local GPU10 export."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train import UNet


PROJECT = Path(__file__).resolve().parent.parent
DEFAULT_SESSION = PROJECT / "data" / "raw_exports" / "session_20260708_215241_v7_4"
RUNS = PROJECT / "runs"
SPLITS = ("train", "val", "test")
COLORS = [(255, 172, 60), (98, 230, 125), (54, 208, 251), (245, 112, 234),
          (255, 235, 100), (255, 111, 86), (184, 144, 255)]
SIZE = (320, 256)  # Width, height; preserve aspect ratio and pad rather than stretching.


def save_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def choose_rows(manifest, rows):
    """Use disjoint, buffered time blocks within each segment, not random adjacent frames."""
    selected = []
    for segment in manifest["segments"]:
        start, end = segment["start"], segment["end_exclusive"]
        length = end - start
        for split, low, high, count in (
            ("train", .06, .56, 200), ("val", .67, .77, 20), ("test", .88, .98, 20)
        ):
            block = [
                rows[index] for index in range(start + int(length * low), start + int(length * high))
                if index in rows and rows[index]["segment_id"] == segment["id"]
            ]
            if len(block) < count:
                raise ValueError(f"Insufficient {split} frames in {segment['id']}")
            selected.extend((split, block[j]) for j in np.linspace(0, len(block) - 1, count, dtype=int))
    indices = [int(row["source_frame_index_0based"]) for _, row in selected]
    if len(set(indices)) != len(indices):
        raise ValueError("Selected frame indices are not unique")
    return selected


def read_masks(session, row, labels, dimensions):
    masks = []
    frame = int(row["source_frame_index_0based"])
    for label in labels:
        expected = f"masks/{label}/frame_{frame:08d}.png"
        if row[label] != expected:
            raise ValueError(f"Incorrect mask mapping: frame {frame}, {label}")
        with Image.open(session / expected) as im:
            mask = np.asarray(im)
            if im.size != dimensions or mask.ndim != 2 or ((mask != 0) & (mask != 255)).any():
                raise ValueError(f"Invalid binary mask: {expected}")
            masks.append(mask == 255)
    return masks


def pad_resize(image, interpolation):
    scale = min(SIZE[0] / image.width, SIZE[1] / image.height)
    w, h = round(image.width * scale), round(image.height * scale)
    canvas = Image.new("L", SIZE)
    canvas.paste(image.resize((w, h), interpolation), ((SIZE[0] - w) // 2, (SIZE[1] - h) // 2))
    return np.asarray(canvas)


def overlay(image, masks, colors):
    result = image.convert("RGB")
    for mask, color in zip(masks, colors):
        binary = Image.fromarray(mask.astype(np.uint8) * 255)
        if binary.getbbox() is None:
            continue
        fill = Image.new("RGB", image.size, color)
        result = Image.composite(fill, result, binary.point(lambda p: p * 0.32))
        outline = binary.filter(ImageFilter.MaxFilter(5))
        outline = np.asarray(outline) > np.asarray(binary.filter(ImageFilter.MinFilter(3)))
        result = Image.composite(fill, result, Image.fromarray(outline))
    return result


def make_alignment_sheets(out, decoded, session, selected, coverages, labels, names, dimensions):
    examples = []
    w = 480
    h = round(dimensions[1] * w / dimensions[0])
    font = ImageFont.load_default(size=19)
    for channel, label in enumerate(labels):
        eligible = np.flatnonzero(coverages[:, channel])
        if not len(eligible):
            raise ValueError(f"Pilot sampling found no positive mask for {names[channel]}")
        ordered = eligible[np.argsort(coverages[eligible, channel])]
        _, row = selected[ordered[len(ordered) // 2]]
        frame = int(row["source_frame_index_0based"])
        examples.append({"label": names[channel], "source_frame_index_0based": frame})
        with Image.open(decoded / f"frame_{frame:08d}.png") as source:
            with Image.open(session / row[label]) as mask:
                marked = overlay(source, [np.asarray(mask) == 255], [COLORS[channel]])
            pair = Image.new("RGB", (w * 2 + 22, h + 46), (24, 31, 38))
            ImageDraw.Draw(pair).text(
                (12, 10), f"{names[channel]} | frame {frame} (zero-based) | original / mask overlay",
                fill=(245, 248, 251), font=font
            )
            pair.paste(source.resize((w, h), Image.Resampling.LANCZOS), (8, 38))
            pair.paste(marked.resize((w, h), Image.Resampling.LANCZOS), (w + 14, 38))
            examples[-1]["image"] = pair
    for page, start in enumerate(range(0, len(examples), 4), 1):
        panels = [example.pop("image") for example in examples[start:start + 4]]
        sheet = Image.new("RGB", (panels[0].width, sum(p.height for p in panels)))
        y = 0
        for panel in panels:
            sheet.paste(panel, (0, y))
            y += panel.height
        sheet.save(out / f"alignment_{page:02d}.png")
    return examples


def prepare(session):
    manifest = json.loads((session / "manifest.json").read_text(encoding="utf-8"))
    names = list(manifest["labels"])
    labels = list(manifest["labels"].values())
    if len(labels) != 7 or manifest["frame_index_base"] != 0:
        raise ValueError("This pilot expects seven channels and zero-based source frame IDs")
    with (session / "frames.csv").open(encoding="utf-8-sig", newline="") as f:
        records = list(csv.DictReader(f))
    rows = {int(row["source_frame_index_0based"]): row for row in records}
    if len(rows) != len(records) or len(rows) != manifest["mask_frames"]:
        raise ValueError("Missing or duplicate frame mappings")
    video = session / manifest["video"]
    with video.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != manifest["video_sha256"]:
            raise ValueError("Source video does not match the export checksum")
    from balanced_split import select
    selected = select(manifest, rows, session)
    frame_ids = [int(row["source_frame_index_0based"]) for _, row in selected]
    dimensions = (manifest["width"], manifest["height"])
    RUNS.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="real-pilot-", dir=RUNS))
    print(f"Pilot folder: {out}", flush=True)
    with tempfile.TemporaryDirectory(prefix="unet-pilot-") as temp_path:
        temp = Path(temp_path)
        decoded = temp / "frames"
        decoded.mkdir()
        decoder = temp / "decode"
        print("Decoding the original MP4 by source frame index…", flush=True)
        subprocess.run(["/usr/bin/swiftc", "-O", "-parse-as-library", "-module-cache-path",
                        str(temp / "modules"), str(PROJECT / "code" / "DecodePilotFrames.swift"),
                        "-o", str(decoder)], check=True)
        subprocess.run([str(decoder), str(video), str(decoded), str(manifest["video_frames"]),
                        *map(str, frame_ids)], check=True)
        images = np.empty((len(selected), SIZE[1], SIZE[0]), dtype=np.uint8)
        targets = np.empty((len(selected), len(labels), SIZE[1], SIZE[0]), dtype=bool)
        coverages = np.zeros((len(selected), len(labels)), dtype=np.int64)
        for j, (_, row) in enumerate(selected):
            with Image.open(decoded / f"frame_{frame_ids[j]:08d}.png") as im:
                if im.size != dimensions:
                    raise ValueError(f"Frame {frame_ids[j]} size {im.size} does not match masks {dimensions}")
                images[j] = pad_resize(im.convert("L"), Image.Resampling.LANCZOS)
            for c, mask in enumerate(read_masks(session, row, labels, dimensions)):
                coverages[j, c] = mask.sum()
                targets[j, c] = pad_resize(
                    Image.fromarray(mask.astype(np.uint8) * 255), Image.Resampling.NEAREST
                ) != 0
        examples = make_alignment_sheets(out, decoded, session, selected, coverages,
                                         labels, names, dimensions)
    split_ids = np.asarray([split for split, _ in selected])
    counts = {s: int((split_ids == s).sum()) for s in SPLITS}
    if counts != {"train": 1000, "val": 100, "test": 100}:
        raise ValueError(f"Unexpected split counts: {counts}")
    for s in SPLITS:
        positive = targets[split_ids == s].any(axis=(2, 3)).sum(axis=0)
        if (positive < 20).any():
            raise ValueError(f"{s}: fewer than 20 positive frames after resizing: {dict(zip(names, positive.tolist()))}")
    print("Coverage (positive frames):", flush=True)
    for c, name in enumerate(names):
        print(name, {s: int((coverages[split_ids == s, c] > 0).sum()) for s in SPLITS}, flush=True)
    if not targets[split_ids == "train"].any(axis=(0, 2, 3)).all():
        raise ValueError("At least one label lost all positive examples in the pilot training tensor")
    np.savez_compressed(out / "pairs.npz", images=images, targets=targets,
                        frame_ids=frame_ids, split_ids=split_ids)
    save_json(out / "preparation.json", {
        "session": manifest["session"], "label_names": names, "label_sources": labels,
        "target_provenance": "Automatic V7.4 masks, not independent ground truth",
        "split_policy": "Label-balanced 10-frame blocks; >=30 unused frames between splits; single scan only",
        "positive_frames_by_split": {s: dict(zip(names, (coverages[split_ids == s] > 0).sum(axis=0).tolist())) for s in SPLITS},
        "source_size": list(dimensions), "model_size": list(SIZE),
        "splits": {split: np.asarray(frame_ids)[split_ids == split].tolist() for split in SPLITS},
        "frames_with_overlap_after_resize": int((targets.sum(axis=1) > 1).any(axis=(1, 2)).sum()),
        "alignment_examples": examples,
    })
    counts = {split: int((split_ids == split).sum()) for split in SPLITS}
    print(f"Prepared {counts['train']} train / {counts['val']} validation / {counts['test']} test frames. Review alignment_01.png and alignment_02.png.", flush=True)
    return out


@torch.inference_mode()
def evaluate(model, loader, names, device):
    model.eval()
    pred_count = np.zeros(len(names), dtype=np.int64)
    truth_count = np.zeros_like(pred_count)
    intersection = np.zeros_like(pred_count)
    frame_count = np.zeros_like(pred_count)
    for images, masks in loader:
        predicted = model(images.to(device=device, dtype=torch.float32) / 255).cpu().numpy() >= 0
        targets = masks.numpy()
        axes = (0, 2, 3)
        pred_count += predicted.sum(axis=axes)
        truth_count += targets.sum(axis=axes)
        intersection += (predicted & targets).sum(axis=axes)
        frame_count += targets.any(axis=(2, 3)).sum(axis=0)
    scores = [float(2 * a / (p + t)) if t else None
              for a, p, t in zip(intersection, pred_count, truth_count)]
    present = [score for score in scores if score is not None]
    if not present:
        raise ValueError("Evaluation split has no foreground")
    return {
        "mean_dice_present_labels": sum(present) / len(present),
        "dice_by_label": dict(zip(names, scores)),
        "positive_frames_by_label": dict(zip(names, frame_count.tolist())),
        "predicted_pixels_by_label": dict(zip(names, pred_count.tolist())),
    }


def fit(prepared, epochs, batch_size, validation_only=False):
    started = time.monotonic()
    meta = json.loads((prepared / "preparation.json").read_text(encoding="utf-8"))
    names = meta["label_names"]
    torch.manual_seed(42)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    with np.load(prepared / "pairs.npz", allow_pickle=False) as data:
        images, targets, split_ids, frame_ids = (data[key] for key in ("images", "targets", "split_ids", "frame_ids"))
    counts = {s: int((split_ids == s).sum()) for s in SPLITS}
    if counts != {"train": 1000, "val": 100, "test": 100} or len(np.unique(frame_ids)) != len(frame_ids):
        raise ValueError(f"Expected 1,000/100/100 unique frames, got {counts}")
    if images.shape != (1200, SIZE[1], SIZE[0]) or targets.shape != (1200, len(names), SIZE[1], SIZE[0]):
        raise ValueError("Prepared tensor shapes do not match the configured model")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        distance = np.abs(frame_ids[split_ids == a, None] - frame_ids[split_ids == b]).min()
        if distance < 31:
            raise ValueError(f"Insufficient source-frame buffer between {a} and {b}: {distance}")
    for split in SPLITS:
        positives = targets[split_ids == split].any(axis=(2, 3)).sum(axis=0)
        if (positives < 20).any():
            raise ValueError(f"{split} has unrepresented labels; prepare the label-balanced dataset before training.")
    loaders = {}
    for split in (("train", "val") if validation_only else SPLITS):
        include = split_ids == split
        ds = TensorDataset(torch.from_numpy(images[include, None]), torch.from_numpy(targets[include]))
        loaders[split] = DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"))
    model = UNet(len(names)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    train_masks = targets[split_ids == "train"]
    prevalence = train_masks.mean(axis=(0, 2, 3))
    weights = np.clip(np.sqrt((1 - prevalence) / np.maximum(prevalence, 1e-6)), 1, 20)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weights, dtype=torch.float32,
                                                            device=device)[:, None, None])
    out = Path(tempfile.mkdtemp(prefix="fit-", dir=prepared))
    run_config = {"prepared": str(prepared), "epochs": epochs, "batch_size": batch_size,
                  "learning_rate": 0.001, "seed": 42, "threshold": 0.5,
                  "device": str(device), "torch_version": str(torch.__version__),
                  "parameters": sum(p.numel() for p in model.parameters()),
                  "split_counts": counts, "positive_weights": weights.tolist(),
                  "validation_only": validation_only, "checkpoint_selection": "maximum validation mean Dice",
                  "model_size": list(SIZE), "labels": names}
    save_json(out / "run_config.json", run_config)
    print(f"Training on {device} | {len(names)} independent labels | outputs: {out}", flush=True)
    history, best = [], -1.0
    for epoch in range(1, epochs + 1):
        epoch_started = time.monotonic()
        model.train()
        losses = []
        for batch_index, (gray, masks) in enumerate(loaders["train"], 1):
            gray = gray.to(device=device, dtype=torch.float32) / 255
            masks = masks.to(device=device, dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            logits = model(gray)
            probabilities = logits.sigmoid()
            axes = (0, 2, 3)
            support = masks.sum(dim=axes)
            prediction = probabilities.sum(dim=axes)
            intersection = (probabilities * masks).sum(dim=axes)
            present = (support > 0).float()
            soft_dice = ((2 * intersection + 1) / (support + prediction + 1) * present).sum()
            loss = criterion(logits, masks) + 1 - soft_dice / present.sum().clamp(min=1)
            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            if batch_index % 50 == 0:
                print(f"Epoch {epoch:02d} batch {batch_index}/{len(loaders['train'])}", flush=True)
        metric = evaluate(model, loaders["val"], names, device)
        score = metric["mean_dice_present_labels"]
        mean_loss = float(np.mean(losses))
        history.append({"epoch": epoch, "loss": mean_loss, "validation": metric,
                        "seconds": time.monotonic() - epoch_started})
        print(f"Epoch {epoch:02d} | loss={mean_loss:.4f} | same-scan val Dice={score:.4f}", flush=True)
        if score > best:
            best = score
            torch.save({"state_dict": model.state_dict(), "labels": names, "epoch": epoch,
                        "model_size": list(SIZE)}, out / "best.pt")
        save_json(out / "progress.json", {"status": "training", "completed_epochs": epoch,
                                          "planned_epochs": epochs, "best_validation_dice": best,
                                          "history": history})
    checkpoint = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    from training_visuals import save_visuals
    save_visuals(model, loaders["val"], names, device, out, "val", byte_inputs=True)
    if not validation_only:
        save_visuals(model, loaders["test"], names, device, out, "test", byte_inputs=True)
    test = None if validation_only else evaluate(model, loaders["test"], names, device)
    save_json(out / "metrics.json", {
        "device": str(device), "label_names": names, "best_epoch": checkpoint["epoch"],
        "target_provenance": meta["target_provenance"], "split_policy": meta["split_policy"],
        "history": history, "test": test,
        "run_config": run_config, "elapsed_seconds": time.monotonic() - started,
    })
    save_json(out / "progress.json", {"status": "complete", "completed_epochs": epochs,
                                      "planned_epochs": epochs, "best_validation_dice": best})
    from report_run import build_report
    build_report(out)
    if test is not None:
        print(f"Same-scan test Dice vs V7.4 masks: {test['mean_dice_present_labels']:.4f}", flush=True)
    else:
        print(f"Best same-scan validation Dice: {best:.4f}; test not evaluated.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--prepared", type=Path)
    mode.add_argument("--train-latest", action="store_true")
    parser.add_argument("--session", type=Path, default=DEFAULT_SESSION)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--validation-only", action="store_true", help="Do not evaluate the test set while developing draft models")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("epochs and batch size must be positive")
    if args.prepare:
        prepare(args.session.resolve())
    else:
        root = args.prepared
        if args.train_latest:
            files = list(RUNS.glob("real-pilot-*/preparation.json"))
            if not files:
                parser.error("prepare the dataset and review the alignment previews first")
            root = max(files, key=lambda file: file.stat().st_mtime).parent
        fit(root.resolve(), args.epochs, args.batch_size, args.validation_only)


if __name__ == "__main__":
    main()
