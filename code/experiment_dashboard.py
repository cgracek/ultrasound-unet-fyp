"""Read saved experiments and build a local comparison dashboard."""
import html, json
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
NAMES={'fit-l5f1uu0s':'17 Nov 2026 — Initial ultrasound pilot', 'fit-binzgdvb':'27 Nov 2026 — Extended small pilot', 'fit-ms_94gry':'2 Dec 2026 — Balanced single-patient baseline', 'multipatient-aqxr6m_d':'22 Dec 2026 — Two-patient training baseline'}

def curves(history):
    lines=[]
    for key,color in [('training','#d27818'),('validation','#087f80')]:
        pts=[]
        for i,h in enumerate(history):
            v=h.get(key,{}).get('mean_dice_present_labels')
            if v is not None: pts.append(f'{50+i*800/max(1,len(history)-1):.1f},{260-v*220:.1f}')
        if pts: lines.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="3"/>')
    return '<p>Orange: training Dice; teal: validation Dice. Vertical range 0–1; horizontal axis: epochs.</p><svg viewBox="0 0 900 300" role="img" aria-label="Training and validation Dice by epoch"><path d="M50 40 V260 H850" fill="none" stroke="gray"/><text x="20" y="45">1</text><text x="20" y="260">0</text>'+''.join(lines)+'</svg>'

def build():
    cards=[]; rows=[]
    newer=[]
    for path in (ROOT/'runs').glob('[47]-label-*/metrics.json'):
        d=json.loads(path.read_text()); cfg=d.get('run_config',{})
        if cfg.get('dataset_sha256') and d.get('history'): newer.append((path,d,cfg))
    for fp,f,fc in [x for x in newer if len(x[1].get('label_names',[]))==4]:
        for sp,s,sc in [x for x in newer if len(x[1].get('label_names',[]))==7]:
            if fc['dataset_sha256']!=sc['dataset_sha256']: continue
            fv=next(h['validation']['dice_by_label'] for h in f['history'] if h['epoch']==f['best_epoch'])
            sv=next(h['validation']['dice_by_label'] for h in s['history'] if h['epoch']==s['best_epoch'])
            labels=list(fv); valid=[n for n in labels if fv[n] is not None and sv[n] is not None]
            entries=''.join(f'<tr><td>{html.escape(n)}</td><td>{sv[n]:.4f}</td><td>{fv[n]:.4f}</td><td>{fv[n]-sv[n]:+.4f}</td></tr>' for n in valid)
            if valid:
                x=sum(sv[n] for n in valid)/len(valid); y=sum(fv[n] for n in valid)/len(valid)
                entries+=f'<tr><th>Mean of {len(valid)} scored labels</th><th>{x:.4f}</th><th>{y:.4f}</th><th>{y-x:+.4f}</th></tr>'
            cards.insert(0,f'<section><h2>Matched dataset: {html.escape(fc["dataset_version"])}</h2><p>Dataset fingerprint matches: identical prepared images, masks and split. Verify run settings and completion before interpretation. Different checkpoint-selection label averages; validation is not a final test. Labels without positive references are omitted from the mean.</p><table><tr><th>Structure</th><th>Seven labels</th><th>Four labels</th><th>Difference</th></tr>{entries}</table><p><a href="{fp.parent.relative_to(ROOT).as_posix()}/results.html">Four-label report</a> · <a href="{sp.parent.relative_to(ROOT).as_posix()}/results.html">Seven-label report</a></p></section>')
    seven=ROOT/'runs/multipatient-aqxr6m_d/metrics.json'
    for four in sorted((ROOT/'runs').glob('four-label-*/metrics.json')):
        if not seven.exists(): continue
        old=json.loads(seven.read_text()); new=json.loads(four.read_text())
        a=next(h['validation']['dice_by_label'] for h in old['history'] if h['epoch']==old['best_epoch'])
        b=next(h['validation']['dice_by_label'] for h in new['history'] if h['epoch']==new['best_epoch'])
        labels=list(b); am=sum(a[n] for n in labels)/len(labels); bm=sum(b.values())/len(labels)
        table=''.join(f'<tr><td>{html.escape(n)}</td><td>{a[n]:.4f}</td><td>{b[n]:.4f}</td><td>{b[n]-a[n]:+.4f}</td></tr>' for n in labels)
        table+=f'<tr><th>Mean of these four only</th><th>{am:.4f}</th><th>{bm:.4f}</th><th>{bm-am:+.4f}</th></tr>'
        rel=four.parent.relative_to(ROOT).as_posix()
        cards.insert(0,f'<section><h2>Four-label versus seven-label model: same patient and same four structures</h2><p>Same training frames, P003 validation frames, settings and references; distinct output heads and independently selected checkpoints. Mean uses the same four labels, not seven. One patient, automatic references; no final test. The model with the highest mean is not necessarily best for every anatomy.</p><table><tr><th>Anatomy</th><th>Seven-label model</th><th>Four-label model</th><th>Difference</th></tr>{table}</table><p><a href="{rel}/results.html">Four-label results and combined overlays</a></p></section>')
    baseline=ROOT/'runs/multipatient-aqxr6m_d/previous_model_same_validation.json'
    current=baseline.with_name('metrics.json')
    if baseline.exists() and current.exists():
        a=json.loads(baseline.read_text())['metrics']; d=json.loads(current.read_text())
        b=next(h['validation'] for h in d['history'] if h['epoch']==d['best_epoch'])
        x=a['mean_dice_present_labels']; y=b['mean_dice_present_labels']
        cards.append(f'<section><h2>Primary comparison: mean Dice on identical P003 frames</h2><table><tr><th>Model</th><th>Mean Dice</th></tr><tr><td>2 December model</td><td>{x:.4f}</td></tr><tr><td>22 December selected model</td><td>{y:.4f}</td></tr><tr><td>Absolute difference</td><td>{y-x:+.4f}</td></tr></table><p>Interpretation: the newer model agrees better with references on this patient. This does not establish improvement on other patients, statistical significance or a causal effect of added data. The newer checkpoint was selected using this validation set.</p></section>')
        names=list(a['dice_by_label'])
        chart=['<svg viewBox="0 0 1100 430" role="img" aria-label="Previous and current model Dice on the same patient by anatomy">']
        for j in range(6):
            y=320-j*54
            chart.append(f'<line x1="70" y1="{y}" x2="1040" y2="{y}" stroke="#d7dfdf"/><text x="20" y="{y+5}">{j/5:.1f}</text>')
        for i,n in enumerate(names):
            x=100+i*150
            chart.append(f'<text x="{x}" y="350" text-anchor="middle" font-size="13">{html.escape(n)}</text>')
        for metric,color in [(a,'#d27818'),(b,'#087f80')]:
            pts=[]
            for i,n in enumerate(names):
                value=metric['dice_by_label'][n]
                if value is None: continue
                x=100+i*150; y=320-value*270
                pts.append(f'{x},{y:.2f}')
                chart.append(f'<circle cx="{x}" cy="{y:.2f}" r="5" fill="{color}"><title>{html.escape(n)}: {value:.4f}</title></circle>')
            chart.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="3"/>')
        chart.append('<text x="100" y="395" fill="#d27818">Orange: previous model (2 Dec)</text><text x="550" y="395" fill="#087f80">Teal: current selected model (22 Dec)</text></svg>')
        cards.append('<section><h2>Same patient comparison — Dice by anatomy</h2><p>Identical 500 P003 frames and reference masks. Higher is better. Connecting lines help comparison across categories; they do not represent time or a continuous anatomical sequence.</p>'+''.join(chart)+'<p>All seven structures improved on this validation patient, but aorta remains close to zero. The mean alone hides substantial differences between structures.</p></section>')
        cr=''
        for n,x in a['dice_by_label'].items():
            y=b['dice_by_label'][n]
            if x is not None and y is not None: cr+=f'<tr><td>{html.escape(n)}</td><td>{x:.4f}</td><td>{y:.4f}</td><td>{y-x:+.4f}</td></tr>'
        cards.append(f'<section><h2>Same held-out patient: previous versus current model</h2><p>Both evaluated on the same 500 P003 frames. Previous mean Dice: {a["mean_dice_present_labels"]:.4f}; current selected mean Dice: {b["mean_dice_present_labels"]:.4f}. Current model selection uses this validation set; this is not final testing or a controlled causal comparison.</p><table><tr><th>Anatomy</th><th>Previous model</th><th>Current selected model</th><th>Difference</th></tr>{cr}</table></section>')
    for path in sorted((ROOT/'runs').rglob('metrics.json')):
        data=json.loads(path.read_text()); history=data.get('history',[])
        if not history or not isinstance(history[0],dict) or 'validation' not in history[0]: continue
        best=data.get('best_epoch')
        selected=next((h for h in history if h.get('epoch')==best),None)
        if not selected: continue
        folder=path.parent; cfg=data.get('run_config',{}); multi='sessions' in cfg
        scope='Separate patient validation' if multi else 'Same-scan development'
        metric=selected['validation']; score=metric['mean_dice_present_labels']
        rel=folder.relative_to(ROOT).as_posix(); name=html.escape(NAMES.get(folder.name,cfg.get('experiment_name',folder.name)))
        progress=json.loads((folder/'progress.json').read_text()) if (folder/'progress.json').exists() else {}
        status=progress.get('status','saved')
        report=f'<a href="{rel}/results.html">Open detailed results and predictions</a>' if (folder/'results.html').exists() else ''
        labelrows=''.join(f'<tr><td>{html.escape(n)}</td><td>{v:.4f}</td></tr>' if v is not None else f'<tr><td>{html.escape(n)}</td><td>N/A</td></tr>' for n,v in metric['dice_by_label'].items())
        cards.append(f'<section><h2>{scope}</h2><p>{name}</p><p>Status: {status}; completed epochs: {len(history)}; selected epoch: {best}</p><h3>Validation Dice: {score:.4f}</h3>{report}<table><tr><th>Structure</th><th>Validation Dice</th></tr>{labelrows}</table><img src="{rel}/learning_curve.png" alt="Learning curve"></section>')
        training=selected.get('training',{}).get('mean_dice_present_labels')
        training_text='Not recorded' if training is None else f'{training:.4f}'
        cards.append(f'<section><h3>{name}: training versus validation</h3><p>Training Dice at selected epoch: {training_text}; validation Dice: {score:.4f}.</p>'+curves(history)+'<p>Interpretation: a persistent widening gap while training improves can suggest overfitting. Validation fluctuation alone does not prove its cause. Historical runs have no recorded training Dice.</p></section>')
        rows.append(f'<tr><td>{name}</td><td>{scope}</td><td>{len(history)}</td><td>{best}</td><td>{score:.4f}</td></tr>')
    (ROOT/'EXPERIMENT_DASHBOARD.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta http-equiv="refresh" content="60"><title>U-Net experiment dashboard</title><style>body{font:17px system-ui;max-width:1150px;margin:40px auto;padding:20px;background:#eef5f4;color:#16383b}section{background:white;padding:25px;margin:25px 0;border-radius:12px}table{border-collapse:collapse;width:100%}td,th{padding:12px;text-align:left;border-bottom:1px solid #ccdada}img{max-width:100%}.warning{padding:20px;background:#fff0cf}</style><h1>U-Net experiments</h1><p class="warning">These runs use different evaluation sets. Do not subtract their Dice scores or claim that adding patients caused improvement or decline. Compare future runs on the same frozen validation patients, frames and reference version. One validation patient is preliminary evidence; no independent final test is reported for the multi-patient run.</p><p>Scores measure agreement with automatic masks, not clinical accuracy. This page refreshes every minute; rebuilding occurs after each future training epoch.</p><table><tr><th>Experiment</th><th>Evaluation</th><th>Epochs completed</th><th>Selected</th><th>Validation Dice</th></tr>'''+''.join(rows)+'</table>'+''.join(cards)+'</html>')
    page=ROOT/'EXPERIMENT_DASHBOARD.html'
    definitions='<section><h2>How to read the dashboard</h2><p><b>Training Dice:</b> overlap on examples used to learn weights, evaluated at the end of each epoch with the model in evaluation mode. Indicates fit, not generalisation.</p><p><b>Validation Dice:</b> overlap on separate patients not used for gradient updates. Used for model selection; not independent final testing.</p><p><b>Training loss:</b> weighted BCE plus soft Dice objective minimised during learning; not a Dice score.</p><p><b>Test:</b> reserved patients evaluated after choices are fixed. No final test is included in the latest experiment.</p><p><b>Overfitting:</b> learning scan-specific patterns that do not transfer reliably to other patients. Training improves while validation stalls or worsens.</p><p><b>Historical comparison table:</b> a timeline, not a ranking: different validation sets and label coverage make raw scores non-comparable.</p></section>'
    page.write_text(page.read_text().replace('<h1>U-Net experiments</h1>','<h1>U-Net experiments</h1>'+definitions))
    print('Dashboard:',page)

if __name__=='__main__': build()
