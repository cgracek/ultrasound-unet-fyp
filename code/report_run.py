"""Build a local, read-only results report from a completed real training run."""
import html
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def build_report(folder):
    folder = Path(folder)
    data = json.loads((folder / 'metrics.json').read_text())
    history = data['history']
    names = data['label_names']
    best = next(row for row in history if row['epoch'] == data['best_epoch'])
    def fmt(x):
        return 'N/A' if x is None else f'{x:.4f}'
    chart = Image.new('RGB', (1200, 650), 'white')
    draw = ImageDraw.Draw(chart)
    font = ImageFont.load_default(size=21)
    small = ImageFont.load_default(size=17)
    draw.text((65, 25), 'Validation Dice by epoch (test data does not select the checkpoint)', fill='#16363c', font=font)
    left, top, width, height = 75, 90, 1060, 460
    for i in range(6):
        y = top + height * (1 - i / 5)
        draw.line((left, y, left + width, y), fill='#d5dddd')
        draw.text((20, y - 10), f'{i/5:.1f}', fill='black', font=small)
    points = [(left + (h['epoch'] - 1) / max(1, len(history) - 1) * width,
               top + height * (1 - h['validation']['mean_dice_present_labels'])) for h in history]
    if len(points) > 1:
        draw.line(points, fill='#007f79', width=4)
    for h, (x, y) in zip(history, points):
        draw.ellipse((x-4, y-4, x+4, y+4), fill='#007f79')
        draw.text((x-7, top+height+15), str(h['epoch']), fill='black', font=small)
    x, y = points[data['best_epoch']-1]
    draw.ellipse((x-8,y-8,x+8,y+8), outline='#be5410', width=3)
    draw.text((75,610), f"Selected epoch {data['best_epoch']}: validation Dice {fmt(best['validation']['mean_dice_present_labels'])}", fill='#16363c', font=font)
    chart.save(folder/'learning_curve.png')
    test = data.get('test')
    rows = ''.join('<tr><td>'+html.escape(n)+'</td><td>'+fmt(best['validation']['dice_by_label'][n])+'</td><td>'+fmt(test['dice_by_label'][n] if test else None)+'</td><td>'+str(test['positive_frames_by_label'][n] if test else 'not evaluated')+'</td></tr>' for n in names)
    cfg = data.get('run_config', {})
    source_ids = {}
    if cfg.get('prepared'):
        with np.load(Path(cfg['prepared']) / 'pairs.npz', allow_pickle=False) as prepared:
            source_ids = {s: prepared['frame_ids'][prepared['split_ids'] == s].tolist() for s in ('val', 'test')}
    preview_index = {}
    galleries = ''
    for split in ('val','test'):
        imgs = sorted((folder/'predictions'/split).glob('sample_*.png'))
        if imgs:
            galleries += '<h2>'+('Validation' if split=='val' else 'Test')+' prediction previews</h2><p>First six examples in saved split order, not chosen by score. These are visual spot checks, not the whole evaluation set.</p>'
            for i, p in enumerate(imgs):
                source_id = source_ids.get(split, [None] * len(imgs))[i]
                relative = p.relative_to(folder).as_posix()
                preview_index[relative] = {'split': split, 'source_frame_index_0based': source_id}
                caption = f'{split} {p.stem}; source frame {source_id} (zero-based)'
                galleries += f'<figure><img src="{relative}" alt="{caption}"><figcaption>{caption}</figcaption></figure>'
    (folder/'preview_index.json').write_text(json.dumps(preview_index, indent=2) + '\n')
    content = f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>U-Net training results</title>
<style>body{{font:18px system-ui;max-width:1100px;margin:40px auto;padding:0 24px;color:#16363c}}h1,h2{{line-height:1.2}}p,li{{line-height:1.5}}img{{max-width:100%;height:auto}}table{{border-collapse:collapse;width:100%}}th,td{{padding:12px;text-align:left;border-bottom:1px solid #ccdada}}.note{{background:#fff0cf;padding:18px}}code{{overflow-wrap:anywhere}}figure{{margin:28px 0}}</style>
<h1>Balanced ultrasound U-Net results</h1><p>{len(history)} epochs completed. Selected epoch: <b>{data['best_epoch']}</b>. Device: {html.escape(data['device'])}.</p>
<p>Prepared split: 1,000 training / 100 validation / 100 test frames. Seven independent mask outputs.</p>
<p><b>Validation Dice: {fmt(best['validation']['mean_dice_present_labels'])}</b><br><b>Test Dice: {fmt(test['mean_dice_present_labels'] if test else None)}</b></p>
<p class="note">Same-scan development evaluation against automatic V7.4 masks. These scores measure mask agreement, not clinical accuracy or performance on new patients. A missing reference on an individual frame may still show N/A.</p>
<img src="learning_curve.png" alt="Validation Dice by epoch"><h2>Per-structure scores</h2>
<p>Each label's Dice pools pixels across its entire evaluation split. The reported mean gives equal weight to represented labels, rather than averaging image-level Dice.</p>
<table><tr><th>Structure</th><th>Validation Dice</th><th>Test Dice</th><th>Positive test frames</th></tr>{rows}</table>
<h2>Training settings</h2><p>Adam learning rate 0.001. Batch size {cfg.get('batch_size', 'see configuration')}. Weighted binary cross-entropy plus soft Dice loss. Threshold 0.5. Fresh initialization, seed 42. Best checkpoint chosen only using validation.</p>
<p><a href="metrics.json">Complete metrics</a> / <a href="run_config.json">Run configuration</a> / <a href="best.pt">Model checkpoint</a></p>
{galleries}<p>Run folder: <code>{html.escape(str(folder.resolve()))}</code></p></html>'''
    (folder/'results.html').write_text(content, encoding='utf-8')
    print(f'Results report: {folder / "results.html"}', flush=True)


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    build_report(p.parse_args().folder)
