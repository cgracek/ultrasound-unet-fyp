"""Read-only GPU10 export coverage audit. No frames, labels or source metadata are deleted."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from PIL import Image

ROOT=Path(__file__).resolve().parent.parent


def audit(session):
    meta=json.loads((session/"manifest.json").read_text())
    labels=list(meta["labels"].values())
    video=session/meta["video"]
    with video.open("rb") as f:
        checksum=hashlib.file_digest(f,"sha256").hexdigest()==meta["video_sha256"]
    total=meta["video_frames"]
    size=(meta["width"],meta["height"])
    if meta["frame_index_base"]!=0 or len(set(labels))!=len(labels):
        raise ValueError("Unsupported mapping")
    counts=dict.fromkeys(labels,0)
    areas=dict.fromkeys(labels,0)
    examples={}; seen=set(); invalid=0; complete=0; empty=0; issues=[]
    with (session/"frames.csv").open(encoding="utf-8-sig",newline="") as f:
        for row in csv.DictReader(f):
            idx=int(row["source_frame_index_0based"])
            if idx in seen or not 0<=idx<total: raise ValueError(f"Duplicate or invalid index: {idx}")
            seen.add(idx); positives={}; valid=True
            for label in labels:
                rel=f"masks/{label}/frame_{idx:08d}.png"
                try:
                    if row[label]!=rel: raise ValueError("path mismatch")
                    with Image.open(session/rel) as im:
                        if im.size!=size or im.mode!="L": raise ValueError("unexpected dimensions or mode")
                        hist=im.histogram()
                        if sum(hist[1:255]): raise ValueError("non-binary mask")
                        positives[label]=hist[255]
                except (KeyError,ValueError,OSError) as exc:
                    valid=False; invalid+=1
                    if len(issues)<20: issues.append({"frame":idx,"label":label,"reason":str(exc)})
            if not valid: continue
            complete+=1
            if not any(positives.values()): empty+=1
            for label,area in positives.items():
                if area:
                    counts[label]+=1; areas[label]+=area; examples.setdefault(label,idx)
    return {"session":meta["session"],"video_frames":total,"mapped_frames":len(seen),
            "manifest_count_matches":len(seen)==meta["mask_frames"],"video_checksum_matches":checksum,
            "unmapped_skip":total-len(seen),"complete_frames":complete,"all_layers_empty":empty,
            "incomplete_frames":len(seen)-complete,"bad_mask_entries":invalid,"issue_examples":issues,
            "positive_frames":counts,"positive_pixels":areas,"first_marked_frame":examples,
            "label_origin":"automatic V7.4, not independently reviewed"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sessions",nargs="*",type=Path)
    a=p.parse_args()
    paths=a.sessions or sorted({m.parent for pattern in ("data/raw_exports/*/manifest.json","data/gpu10/exports/*/manifest.json")
                                for m in ROOT.glob(pattern)})
    if not paths: p.error("No exports found")
    from tempfile import mkdtemp
    (ROOT/"runs").mkdir(exist_ok=True)
    dest=Path(mkdtemp(dir=ROOT/"runs",prefix="coverage-"))
    reports=[]
    for s in paths:
        report=audit(s)
        if report["session"] in [r["session"] for r in reports]: raise ValueError("Duplicate session ID")
        reports.append(report)
        print(json.dumps(report,indent=2),flush=True)
    (dest/"coverage.json").write_text(json.dumps(reports,indent=2))
    print("Saved:",dest/"coverage.json")
    if any(not r["video_checksum_matches"] or not r["manifest_count_matches"] or r["incomplete_frames"] for r in reports):
        raise SystemExit("Export issues found. See report before training.")


if __name__=="__main__": main()
