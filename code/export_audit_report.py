"""Render an export audit as a readable HTML page; does not assign patient splits."""
import argparse
import html
import json
from pathlib import Path

def build(source):
    reports = json.loads(source.read_text())
    labels = list(reports[0]['positive_frames'])
    names = [r['session'] for r in reports]
    head = ''.join('<th>'+html.escape(n)+'</th>' for n in names)
    rows = ''.join('<tr><td>'+html.escape(label)+'</td>'+''.join(
        '<td>'+str(r['positive_frames'].get(label, 0))+'</td>' for r in reports)+'</tr>' for label in labels)
    status = ''.join('<tr><td>'+html.escape(r['session'])+'</td><td>'+str(r['mapped_frames'])+
        '</td><td>'+str(r['bad_mask_entries'])+'</td><td>'+str(r['video_checksum_matches'])+
        '</td><td>'+str(r['all_layers_empty'])+'</td></tr>' for r in reports)
    output = source.with_name('DATA_READINESS.html')
    output.write_text(f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Ultrasound data readiness</title>
<style>body{{font:17px system-ui;max-width:1200px;margin:40px auto;padding:20px;color:#193b40}}table{{border-collapse:collapse;width:100%}}td,th{{padding:12px;border-bottom:1px solid #ccdada;text-align:left}}h1,h2{{color:#087e80}}.note{{padding:18px;background:#fff1cd}}</style>
<h1>Three-session ultrasound data audit</h1><p>Read-only checks of original exports. No training or split assignment has been performed.</p>
<table><tr><th>Session</th><th>Mapped frames</th><th>Invalid mask entries</th><th>Video checksum matches</th><th>All layers empty</th></tr>{status}</table>
<h2>Frames with a positive reference mask</h2><p>A frame may contain multiple structures, so these counts overlap. Counts do not establish anatomical correctness.</p>
<table><tr><th>Structure</th>{head}</tr>{rows}</table>
<p class="note">Patient identities must be confirmed before patient-separated training, validation and testing. Session names alone do not prove independent patients. References are automatic V7.4 pipeline masks, not independently expert-verified ground truth.</p>
<h2>What this checks</h2><p>Video integrity against the manifest, CSV frame bounds and uniqueness, mask availability, matching dimensions, binary pixel values, and per-label coverage. Visual image–mask alignment and expert annotation quality require separate review.</p>
<p><a href="coverage.json">Detailed audit data</a></p></html>''', encoding='utf-8')
    print(output)
    return output

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('coverage', type=Path)
    build(parser.parse_args().coverage)
