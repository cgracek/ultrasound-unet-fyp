"""Patient-separated automatic-mask baseline. No test-set evaluation."""
import argparse, csv, hashlib, html, json, platform, subprocess, tempfile, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
import av
from torch import nn
from torch.utils.data import Dataset, DataLoader
from train import UNet
from real_pilot import PROJECT, SIZE, pad_resize, save_json
from training_visuals import combined, save_visuals

@torch.inference_mode()
def evaluate(model, loader, names, device):
    model.eval(); totals=np.zeros((4,len(names)),dtype=np.int64); positives=np.zeros(len(names),dtype=np.int64)
    for x,y in loader:
        pred=(model(x.to(device,dtype=torch.float32)/255).cpu().numpy()>=0); ref=y.numpy().astype(bool)
        for i,v in enumerate((pred & ref,pred & ~ref,~pred & ref,~pred & ~ref)): totals[i]+=v.sum(axis=(0,2,3))
        positives+=ref.any(axis=(2,3)).sum(axis=0)
    per={}
    for n,(tp,fp,fn,tn),count in zip(names,totals.T,positives):
        per[n]={'dice':float(2*tp/(2*tp+fp+fn)) if tp+fn else None,'iou':float(tp/(tp+fp+fn)) if tp+fn else None,
                'precision':float(tp/(tp+fp)) if tp+fp else None,'recall':float(tp/(tp+fn)) if tp+fn else None,
                'tp':int(tp),'fp':int(fp),'fn':int(fn),'tn':int(tn),'positive_frames':int(count)}
    scores=[v['dice'] for v in per.values() if v['dice'] is not None]
    if not scores: raise ValueError('No validation reference positives')
    return {'mean_dice_present_labels':float(np.mean(scores)), 'dice_by_label':{n:v['dice'] for n,v in per.items()},
            'positive_frames_by_label':dict(zip(names,positives.tolist())),'by_label':per}

def validate_spec(spec):
    patients, videos = {}, set()
    for s in spec['sessions']:
        if s['split'] not in ('train','val'): raise ValueError('Only train/val permitted')
        if s['patient'] in patients: raise ValueError('Duplicate patient: consolidate sessions before use')
        patients[s['patient']] = s['split']
        root = PROJECT/s['export']
        m = json.loads((root/'manifest.json').read_text())
        if m['video_sha256'] in videos: raise ValueError('Duplicate source video')
        videos.add(m['video_sha256'])
        if list(m['labels']) != spec['labels']: raise ValueError('Label order mismatch')
    if set(patients.values()) != {'train','val'}: raise ValueError('Need separate training and validation patients')

def prepare(spec, out):
    validate_spec(spec)
    records=[]; coverage={}; pixels=np.zeros(7,dtype=np.int64); train_pixels=0
    with tempfile.TemporaryDirectory(prefix='unet-multi-') as tmp:
        tmp=Path(tmp)
        for s in spec['sessions']:
            root=PROJECT/s['export']; m=json.loads((root/'manifest.json').read_text())
            with (root/m['video']).open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=m['video_sha256']: raise ValueError('Video digest mismatch')
            with (root/'frames.csv').open(newline='',encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
            ids=[int(r['source_frame_index_0based']) for r in rows]
            if len(set(ids))!=len(ids) or len(rows)!=m['mask_frames']: raise ValueError('Invalid mapping')
            rows=sorted(rows,key=lambda r:int(r['source_frame_index_0based']))
            idx=np.linspace(0,len(rows)-1,min(s['frames'],len(rows)),dtype=int)
            selected=[rows[i] for i in idx]; requested=[int(r['source_frame_index_0based']) for r in selected]
            if not all(0<=i<m['video_frames'] for i in requested): raise ValueError('Frame out of range')
            decoded=tmp/s['patient']; decoded.mkdir()
            print('Preparing',s['patient'],s['split'],len(selected),'frames',flush=True)
            wanted=set(requested); found=set(); count=0; previous=None
            with av.open(str(root/m['video'])) as container:
                for frame_index,frame in enumerate(container.decode(video=0)):
                    if frame.pts is None or (previous is not None and frame.pts<previous): raise ValueError('Invalid presentation order')
                    previous=frame.pts; count+=1
                    if frame_index in wanted:
                        frame.to_image().save(decoded/f'frame_{frame_index:08d}.png'); found.add(frame_index)
            if count!=m['video_frames'] or found!=wanted: raise ValueError('Decoded frame count or selected indices mismatch')
            print('Decoded',count,'source frames with PyAV; extracted',len(found),flush=True)
            dest=out/'prepared'/s['patient']; dest.mkdir(parents=True)
            positive=np.zeros(7,dtype=np.int64); area=np.zeros(7,dtype=np.int64)
            preview_positions=set(np.linspace(0,len(selected)-1,4,dtype=int).tolist())
            for j,row in enumerate(selected):
                frame=int(row['source_frame_index_0based']); name=f'frame_{frame:08d}'
                with Image.open(decoded/(name+'.png')) as im:
                    if im.size!=(m['width'],m['height']): raise ValueError('Image dimensions mismatch')
                    gray=pad_resize(im.convert('L'),Image.Resampling.LANCZOS)
                layers=[]
                for label,folder in m['labels'].items():
                    expected=f'masks/{folder}/{name}.png'
                    if row[folder]!=expected: raise ValueError('Mask mapping mismatch')
                    with Image.open(root/expected) as mask:
                        if mask.size!=(m['width'],m['height']) or mask.mode!='L' or sum(mask.histogram()[1:255]): raise ValueError('Invalid mask')
                        layers.append(pad_resize(mask,Image.Resampling.NEAREST)>0)
                target=np.stack(layers)
                positive+=target.any(axis=(1,2)); area+=target.sum(axis=(1,2))
                path=dest/(name+'.npz'); np.savez_compressed(path,image=gray,target=target)
                records.append({'patient':s['patient'],'session':m['session'],'frame':frame,'split':s['split'],'path':str(path.relative_to(out))})
                if j in preview_positions:
                    sheet=Image.new('RGB',(SIZE[0]*2,SIZE[1]+35),'white')
                    sheet.paste(Image.fromarray(gray).convert('RGB'),(0,35)); sheet.paste(combined(gray,target),(SIZE[0],35))
                    ImageDraw.Draw(sheet).text((8,8),f"{s['patient']} frame {frame}: original / automatic reference",fill='black')
                    ad=out/'alignment'; ad.mkdir(exist_ok=True); sheet.save(ad/f'{s["patient"]}_{frame}.png')
            coverage[s['patient']]={'split':s['split'],'frames':len(selected),'positive_frames':dict(zip(spec['labels'],positive.tolist()))}
            if not positive.all(): raise ValueError('Selected patient subset lacks label positives: '+s['patient'])
            if s['split']=='train': pixels+=area; train_pixels+=len(selected)*SIZE[0]*SIZE[1]
    save_json(out/'prepared_index.json',records)
    save_json(out/'coverage.json',coverage)
    freq=pixels/train_pixels
    return records,np.clip(np.sqrt((1-freq)/np.maximum(freq,1e-6)),1,20)

class Pairs(Dataset):
    def __init__(self,root,records): self.root,self.records=root,records
    def __len__(self): return len(self.records)
    def __getitem__(self,i):
        with np.load(self.root/self.records[i]['path'],allow_pickle=False) as d:
            return torch.from_numpy(d['image'].copy()[None]),torch.from_numpy(d['target'].copy())

def report(out, history, best_epoch, status):
    def f(v): return 'N/A' if v is None else f'{v:.4f}'
    selected=next(h for h in history if h['epoch']==best_epoch)
    labels=list(selected['validation']['dice_by_label'])
    rows=''.join(f'<tr><td>{html.escape(n)}</td><td>{f(selected["validation"]["dice_by_label"][n])}</td><td>{f(selected["validation"]["by_label"][n]["iou"])}</td><td>{selected["validation"]["positive_frames_by_label"][n]}</td></tr>' for n in labels)
    confusion=''.join(f'<tr><td>{html.escape(n)}</td>'+''.join(f'<td>{selected["validation"]["by_label"][n][k]}</td>' for k in ('tp','fp','fn','tn'))+'</tr>' for n in labels)
    chart=Image.new('RGB',(1000,450),'white'); draw=ImageDraw.Draw(chart)
    draw.text((25,15),'Validation mean Dice by epoch (one held-out patient)',fill='black')
    points=[(60+i*880/max(len(history)-1,1),390-h['validation']['mean_dice_present_labels']*330) for i,h in enumerate(history)]
    for j in range(6):
        y=390-j*66; draw.line((60,y,950,y),fill='#dddddd'); draw.text((15,y-5),str(j/5),fill='black')
    if len(points)>1: draw.line(points,fill='#008080',width=3)
    for h,(x,y) in zip(history,points): draw.ellipse((x-3,y-3,x+3,y+3),fill='#008080'); draw.text((x-3,405),str(h['epoch']),fill='black')
    chart.save(out/'learning_curve.png')
    gallery=''.join(f'<img src="{p.relative_to(out).as_posix()}" alt="Combined reference and prediction masks">' for p in sorted((out/'predictions/val').glob('*.png')))
    epochrows=''.join(f'<tr><td>{h["epoch"]}</td><td>{h["loss"]:.4f}</td><td>{f(h["validation"]["mean_dice_present_labels"])}</td></tr>' for h in history)
    (out/'results.html').write_text(f'''<!doctype html><html><meta charset="utf-8"><meta http-equiv="refresh" content="60"><title>Multi-patient U-Net results</title><style>body{{font:18px system-ui;max-width:1100px;margin:40px auto;padding:20px;color:#193b40}}img{{max-width:100%}}table{{border-collapse:collapse}}td,th{{padding:12px;border-bottom:1px solid #ccc}}.note{{background:#fff0cd;padding:20px}}</style>
<h1>Patient-separated U-Net baseline</h1><p>Status: {status}. Completed epochs: {len(history)}. Best validation checkpoint: epoch {best_epoch}.</p>
<p>Patient-separated training and validation. See run configuration for patient and frame counts. No test evaluation.</p><p class="note">Automatic V7.4 references; Dice measures mask agreement, not clinical or educational accuracy. Compare runs only on the same validation patients, frames and reference versions.</p>
<h2>Best checkpoint validation Dice: {f(selected['validation']['mean_dice_present_labels'])}</h2><img src="learning_curve.png"><table><tr><th>Anatomy</th><th>Validation Dice</th><th>IoU</th><th>Positive frames</th></tr>{rows}</table><h2>Binary confusion counts per anatomy</h2><p>Counts are pixel agreement with automatic references, not expert-confirmed errors.</p><table><tr><th>Anatomy</th><th>TP</th><th>FP</th><th>FN</th><th>TN</th></tr>{confusion}</table><h2>Training history</h2><table><tr><th>Epoch</th><th>Training loss</th><th>Validation Dice</th></tr>{epochrows}</table>
<h2>Best-checkpoint previews</h2><p>Six fixed, evenly spaced validation examples. Per-image N/A means no positive reference on that image; see the aggregate table above.</p>{gallery}<p><a href="metrics.json">Metrics</a> · <a href="run_config.json">Configuration</a> · <a href="coverage.json">Coverage</a> · <a href="alignment/">Alignment checks</a></p></html>''')

def train(out,spec,records,weights,epochs,batch):
    torch.manual_seed(42); np.random.seed(42); torch.set_num_threads(4)
    device=torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    datasets={s:Pairs(out,[r for r in records if r['split']==s]) for s in ('train','val')}
    loaders={s:DataLoader(d,batch_size=batch,shuffle=s=='train',num_workers=0) for s,d in datasets.items()}
    preview_ids=np.linspace(0,len(datasets['val'])-1,6,dtype=int).tolist()
    previews=DataLoader(torch.utils.data.Subset(datasets['val'],preview_ids),batch_size=batch)
    save_json(out/'preview_index.json',[datasets['val'].records[i] for i in preview_ids])
    model=UNet(7).to(device); opt=torch.optim.Adam(model.parameters(),lr=.001)
    criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weights,dtype=torch.float32,device=device)[:,None,None])
    cfg={**spec,'epochs':epochs,'batch_size':batch,'device':str(device),'torch':torch.__version__,'python':platform.python_version(),'decoder':'PyAV '+av.__version__,'learning_rate':.001,'threshold':.5,'seed':42,'model_size':list(SIZE),'positive_weights':weights.tolist(),'fresh_initialization':True,'test_evaluated':False}
    save_json(out/'run_config.json',cfg)
    history=[]; best=-1; best_epoch=0
    for epoch in range(1,epochs+1):
        model.train(); losses=[]; start=time.monotonic()
        for bi,(x,y) in enumerate(loaders['train'],1):
            x=x.to(device,dtype=torch.float32)/255; y=y.to(device,dtype=torch.float32)
            opt.zero_grad(set_to_none=True); logits=model(x); prob=logits.sigmoid(); axes=(0,2,3)
            support=y.sum(axes); present=(support>0).float()
            dice=((2*(prob*y).sum(axes)+1)/(prob.sum(axes)+support+1)*present).sum()/present.sum().clamp(min=1)
            loss=criterion(logits,y)+1-dice
            if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
            loss.backward(); opt.step(); losses.append(loss.item())
            if bi%50==0: print(f'Epoch {epoch} batch {bi}/{len(loaders["train"])}',flush=True)
        metric=evaluate(model,loaders['val'],spec['labels'],device)
        train_metric=evaluate(model,DataLoader(datasets['train'],batch_size=batch,shuffle=False),spec['labels'],device)
        history.append({'epoch':epoch,'loss':float(np.mean(losses)),'training':train_metric,'validation':metric,'seconds':time.monotonic()-start})
        if metric['mean_dice_present_labels']>best:
            best=metric['mean_dice_present_labels']; best_epoch=epoch
            torch.save({'state_dict':model.state_dict(),'labels':spec['labels'],'epoch':epoch,'model_size':list(SIZE)},out/'best.pt')
            save_visuals(model,previews,spec['labels'],device,out,'val',byte_inputs=True)
        status='complete' if epoch==epochs else 'training'
        save_json(out/'metrics.json',{'history':history,'best_epoch':best_epoch,'test':None,'label_names':spec['labels'],'run_config':cfg})
        save_json(out/'progress.json',{'status':status,'completed_epochs':epoch,'planned_epochs':epochs,'best_validation_dice':best})
        report(out,history,best_epoch,status)
        from experiment_dashboard import build
        build()
        print(f'Epoch {epoch}: loss={np.mean(losses):.4f} validation Dice={metric["mean_dice_present_labels"]:.4f}; best={best:.4f}',flush=True)
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('config',type=Path); p.add_argument('--epochs',type=int,default=20); p.add_argument('--batch-size',type=int,default=4); p.add_argument('--prepare-only',action='store_true'); p.add_argument('--prepared',type=Path)
    a=p.parse_args(); spec=json.loads(a.config.read_text()); validate_spec(spec)
    out=a.prepared or Path(tempfile.mkdtemp(prefix='multipatient-',dir=PROJECT/'runs'))
    print('RUN_FOLDER',out,flush=True)
    save_json(PROJECT/'LATEST_MULTIPATIENT_RUN.json',{'run':str(out),'report':str(out/'results.html'),'progress':str(out/'progress.json')})
    try:
        if a.prepared:
            saved=json.loads((out/'dataset_config.json').read_text())
            if saved!=spec: raise ValueError('Prepared config differs')
            records=json.loads((out/'prepared_index.json').read_text()); weights=np.array(json.loads((out/'training_weights.json').read_text()))
        else:
            save_json(out/'dataset_config.json',spec); save_json(out/'progress.json',{'status':'preparing'})
            records,weights=prepare(spec,out); save_json(out/'training_weights.json',weights.tolist()); save_json(out/'progress.json',{'status':'prepared'})
        if not a.prepare_only: train(out,spec,records,weights,a.epochs,a.batch_size)
    except Exception as exc:
        save_json(out/'progress.json',{'status':'failed','error':str(exc)}); raise

if __name__=='__main__': main()
