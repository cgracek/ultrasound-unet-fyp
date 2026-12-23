"""Controlled four-label comparison on the identical prepared patient split."""
import json, tempfile
from pathlib import Path
import numpy as np
import torch
import multipatient as m
import training_visuals as visuals

ROOT=m.PROJECT
SOURCE=ROOT/'runs/multipatient-aqxr6m_d'
LABELS=['liver','hepatic vein','right kidney','inferior vena cava']
spec=json.loads((SOURCE/'dataset_config.json').read_text())
indices=[spec['labels'].index(n) for n in LABELS]
records=json.loads((SOURCE/'prepared_index.json').read_text())
assert {r['patient'] for r in records if r['split']=='train'}=={'P001','P002'}
assert {r['patient'] for r in records if r['split']=='val'}=={'P003'}
assert sum(r['split']=='train' for r in records)==2000 and sum(r['split']=='val' for r in records)==500
assert len({(r['patient'],r['frame']) for r in records})==len(records)
for r in records:
    r['path']=str((SOURCE/r['path']).resolve())
weights=np.array(json.loads((SOURCE/'training_weights.json').read_text()))[indices]
original_pairs=m.Pairs
class FourPairs(original_pairs):
    def __getitem__(self,i):
        x,y=super().__getitem__(i)
        return x,y[indices]
m.Pairs=FourPairs
original_unet=m.UNet
m.UNet=lambda ignored: original_unet(4)
visuals.COLORS=[visuals.COLORS[i] for i in indices]
spec['labels']=LABELS
spec['experiment_name']='Four structures — same patients and frames'
spec['comparison_source']=str(SOURCE)
spec['channel_indices_in_seven_label_export']=indices
out=Path(tempfile.mkdtemp(prefix='four-label-',dir=ROOT/'runs'))
m.save_json(out/'dataset_config.json',spec)
m.save_json(out/'prepared_index.json',records)
m.save_json(out/'training_weights.json',weights.tolist())
m.save_json(out/'progress.json',{'status':'starting','planned_epochs':20})
print('RUN_FOLDER',out,flush=True)
try:
    m.train(out,spec,records,weights,20,4)
except Exception as e:
    m.save_json(out/'failure.json',{'error':str(e)})
    raise
