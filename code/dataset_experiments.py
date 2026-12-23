"""Prepare versioned seven-layer data and train comparable four/seven-label runs."""
import argparse, copy, hashlib, json, tempfile
from pathlib import Path
import numpy as np
import multipatient as m
import training_visuals as visuals

ROOT=m.PROJECT
FOUR=['liver','hepatic vein','right kidney','inferior vena cava']

def validate(spec):
    m.validate_spec(spec)
    if len(spec['labels'])!=7 or len(set(spec['labels']))!=7 or not set(FOUR)<=set(spec['labels']):
        raise ValueError('Seven known unique labels required')
    for s in spec['sessions']:
        if not isinstance(s['frames'],int) or s['frames']<1: raise ValueError('Positive integer frame count required')
        root=(ROOT/s['export']).resolve()
        if not root.is_relative_to((ROOT/'data/raw_exports').resolve()): raise ValueError('Export must be inside data/raw_exports')

def fingerprint(records, spec):
    sessions={s['patient']:json.loads((ROOT/s['export']/'manifest.json').read_text()) for s in spec['sessions']}
    lines=[]
    for r in records:
        meta=sessions[r['patient']]
        # The prepared bytes capture masks AND image transforms, not only frame IDs.
        path=Path(r['absolute_path'])
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append([r['patient'],r['session'],r['frame'],r['split'],meta['video_sha256'],digest])
    return hashlib.sha256(json.dumps(sorted(lines),separators=(',',':')).encode()).hexdigest()

def prepare(config):
    spec=json.loads(config.read_text()); validate(spec)
    out=Path(tempfile.mkdtemp(prefix='dataset-',dir=ROOT/'runs'))
    m.save_json(out/'dataset_config.json',spec); m.save_json(out/'progress.json',{'status':'preparing'})
    try:
        records,weights=m.prepare(spec,out)
        for r in records: r['absolute_path']=str((out/r['path']).resolve())
        ident=fingerprint(records,spec)
        m.save_json(out/'prepared_index.json',records)
        m.save_json(out/'training_weights.json',weights.tolist())
        m.save_json(out/'identity.json',{'dataset_sha256':ident,'dataset_version':spec['dataset_version'],'counts':{s:sum(r['split']==s for r in records) for s in ['train','val']}})
        m.save_json(out/'progress.json',{'status':'prepared'})
    except Exception as e:
        m.save_json(out/'progress.json',{'status':'failed','error':str(e)}); raise
    print('DATASET',out,flush=True); return out

def train(dataset, count, epochs, batch):
    dataset=dataset.resolve(); spec=json.loads((dataset/'dataset_config.json').read_text()); validate(spec)
    if json.loads((dataset/'progress.json').read_text())['status']!='prepared': raise ValueError('Dataset preparation incomplete')
    records=json.loads((dataset/'prepared_index.json').read_text())
    identity=json.loads((dataset/'identity.json').read_text())
    if fingerprint(records,spec)!=identity['dataset_sha256']: raise ValueError('Prepared data changed; create a new dataset version')
    labels=spec['labels'] if count==7 else FOUR
    idx=[spec['labels'].index(n) for n in labels]
    source_weights=np.array(json.loads((dataset/'training_weights.json').read_text()))
    for r in records: r['path']=r['absolute_path']
    Base=m.Pairs
    class SelectedPairs(Base):
        def __getitem__(self,i):
            x,y=super().__getitem__(i); return x,y[idx]
    m.Pairs=SelectedPairs
    Original=m.UNet; m.UNet=lambda ignored: Original(count)
    visuals.COLORS=[visuals.COLORS[i] for i in idx]
    out=Path(tempfile.mkdtemp(prefix=f'{count}-label-',dir=ROOT/'runs'))
    run_spec=copy.deepcopy(spec); run_spec.update(labels=labels,experiment_name=f'{spec["dataset_version"]} — {count} labels',dataset_sha256=identity['dataset_sha256'],prepared_dataset=str(dataset),checkpoint_selection='best validation mean across model labels',test_evaluated=False)
    m.save_json(out/'dataset_config.json',run_spec); m.save_json(out/'prepared_index.json',records)
    m.save_json(out/'progress.json',{'status':'starting','planned_epochs':epochs})
    print('RUN_FOLDER',out,flush=True)
    try: m.train(out,run_spec,records,source_weights[idx],epochs,batch)
    except Exception as e:
        m.save_json(out/'failure.json',{'error':str(e)}); raise
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('prepare'); a.add_argument('config',type=Path)
    a=sub.add_parser('train'); a.add_argument('dataset',type=Path); a.add_argument('--labels',type=int,choices=[4,7],required=True); a.add_argument('--epochs',type=int,default=20); a.add_argument('--batch-size',type=int,default=4)
    args=p.parse_args()
    if args.action=='prepare': prepare(args.config)
    else:
        if args.epochs<1 or args.batch_size<1: p.error('epochs and batch size must be positive')
        train(args.dataset,args.labels,args.epochs,args.batch_size)
if __name__=='__main__': main()
