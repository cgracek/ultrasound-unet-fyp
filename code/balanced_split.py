import numpy as np
from PIL import Image

def select(manifest, rows, session):
    labels=list(manifest["labels"].values())
    blocks=[]; coverage=[]
    for seg in manifest["segments"]:
        for start in range(seg["start"],seg["end_exclusive"]-9,10):
            ids=list(range(start,start+10))
            if not all(i in rows for i in ids): continue
            counts=np.zeros(len(labels),dtype=int)
            for i in ids:
                for c,label in enumerate(labels):
                    with Image.open(session/rows[i][label]) as im:
                        if im.size!=(manifest["width"],manifest["height"]) or im.mode!="L": raise ValueError("Invalid mask dimensions/mode")
                        hist=im.histogram()
                        if sum(hist[1:255]): raise ValueError("Non-binary mask")
                        counts[c]+=hist[255]>0
            blocks.append(ids); coverage.append(counts)
    starts=np.array([b[0] for b in blocks]); cov=np.array(coverage)
    rng=np.random.default_rng(42)
    # Require at least 30 unused source frames between sets.
    conflict=np.abs(starts[:,None]-starts[None,:])<40
    for attempt in range(2000):
        chosen={}; forbidden=np.zeros(len(blocks),bool)
        for split in ("val","test"):
            picks=[]; total=np.zeros(len(labels),int)
            for step in range(10):
                available=np.flatnonzero(~forbidden)
                if not len(available): break
                deficit=np.maximum(20-total,0)
                gain=np.minimum(cov[available],deficit).sum(axis=1)
                score=gain+rng.random(len(available))*3
                k=available[np.argmax(score)]
                picks.append(k); total+=cov[k]; forbidden |= conflict[k]
            if len(picks)!=10 or (total<20).any(): break
            chosen[split]=picks
        if len(chosen)!=2: continue
        available=list(np.flatnonzero(~forbidden))
        if len(available)<100: continue
        picks=[]; total=np.zeros(len(labels),int)
        for step in range(100):
            # Inverse-coverage weighting prioritizes the currently underrepresented labels.
            weights=1/(total+10)
            score=(cov[available]*weights).sum(axis=1)+rng.random(len(available))*.002
            k=available.pop(int(np.argmax(score))); picks.append(k); total+=cov[k]
        if (total<20).any(): continue
        chosen["train"]=picks
        result=[(s,rows[i]) for s in ("train","val","test") for k in sorted(chosen[s]) for i in blocks[k]]
        for a,b in (("train","val"),("train","test"),("val","test")):
            assert min(abs(starts[x]-starts[y]) for x in chosen[a] for y in chosen[b])>=40
        return result
    raise ValueError("No feasible 1000/100/100 split with >=20 positives per label and 30-frame buffers found")
