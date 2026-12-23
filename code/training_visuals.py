"""Automatic per-label visual outputs from the selected training checkpoint."""
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageFilter

COLORS = [(255,166,50),(80,235,115),(50,205,255),(235,95,220),
          (255,230,60),(255,100,85),(180,135,255)]


def combined(gray, masks):
    base = np.repeat(gray[...,None],3,axis=2).astype(float)
    colors = np.zeros_like(base)
    overlap = np.zeros(gray.shape, dtype=float)
    for c, mask in enumerate(masks):
        colors[mask] += COLORS[c % len(COLORS)]
        overlap[mask] += 1
    selected = overlap > 0
    base[selected] = .62*base[selected] + .38*colors[selected]/overlap[selected,None]
    result = Image.fromarray(base.clip(0,255).astype("uint8"))
    # Mean-color fills preserve visible overlap; colored boundaries identify each layer.
    for c, mask in enumerate(masks):
        binary = Image.fromarray(mask.astype("uint8")*255)
        edge = mask & (np.asarray(binary.filter(ImageFilter.MinFilter(3))) == 0)
        result.paste(COLORS[c % len(COLORS)], mask=Image.fromarray(edge.astype("uint8")*255))
    return result


@torch.inference_mode()
def save_visuals(model, loader, names, device, out, split, byte_inputs=False):
    model.eval()
    dest = out / "predictions" / split
    dest.mkdir(parents=True, exist_ok=True)
    count = 0
    for batch in loader:
        images, masks = batch[:2]
        known = batch[2] if len(batch) == 3 else torch.ones(masks.shape[:2], dtype=torch.bool)
        x = images.to(device=device, dtype=torch.float32)
        if byte_inputs:
            x = x / 255
        predictions = model(x).sigmoid().cpu().numpy() >= .5
        gray = (x.cpu().numpy()[:, 0].clip(0, 1) * 255).astype("uint8")
        for b in range(len(images)):
            h, w = gray[b].shape
            sheet = Image.new("RGB", (w*3, h+85+24*len(names)), "#182029")
            draw = ImageDraw.Draw(sheet)
            font = ImageFont.load_default(size=14)
            for j,title in enumerate(("Original ultrasound","Reference masks","U-Net prediction")):
                draw.text((j*w+8,10),title,fill="white",font=font)
            reference = masks[b].numpy() > 0
            reference = reference & known[b].numpy()[:,None,None]
            sheet.paste(Image.fromarray(gray[b]).convert("RGB"),(0,36))
            sheet.paste(combined(gray[b], reference),(w,36))
            sheet.paste(combined(gray[b], predictions[b]),(2*w,36))
            draw.text((8,h+45),"All structures shown together. Overlapping fills blend; outlines retain label colors.",fill="white",font=font)
            for c, name in enumerate(names):
                ref = masks[b,c].numpy() > 0
                pred = predictions[b,c]
                supported = bool(known[b,c])
                total = ref.sum()+pred.sum()
                dice = f"{2*(ref & pred).sum()/total:.3f}" if supported and ref.any() else "N/A"
                y = h+75+c*24
                draw.rectangle((8,y,22,y+14),fill=COLORS[c % len(COLORS)])
                status = f"Dice {dice}" if supported else "Reference unreviewed"
                draw.text((30,y), f"{name} | {status}",fill="white",font=font)
            sheet.save(dest/f"sample_{count:03d}.png")
            count+=1
            if count == 6:
                return
