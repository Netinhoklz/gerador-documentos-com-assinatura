# -*- coding: utf-8 -*-
"""
Verificador do dataset YOLO de assinaturas.

Le as imagens e os arquivos de label (.txt) JA GRAVADOS em disco, desenha as
bounding boxes lidas dos labels sobre as imagens (overlay) e imprime um
relatorio de estatisticas (contagem, distribuicao de tamanhos, caixas minusculas,
caixas fora do quadro, negativos).

Uso:
    python verificar_labels.py [pasta_dataset] [split] [n_overlays]
    ex: python verificar_labels.py dataset_yolo_assinaturas train 16
"""
import os
import sys
import glob
import random
import statistics as st
from PIL import Image, ImageDraw


def load_boxes(lbl_path, W, H):
    boxes = []
    if not os.path.exists(lbl_path):
        return boxes
    with open(lbl_path, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            parts = ln.split()
            if len(parts) != 5:
                boxes.append(("BAD", ln)); continue
            c, cx, cy, w, h = parts
            cx, cy, w, h = float(cx), float(cy), float(w), float(h)
            x0 = (cx - w / 2) * W; y0 = (cy - h / 2) * H
            x1 = (cx + w / 2) * W; y1 = (cy + h / 2) * H
            boxes.append((int(c), x0, y0, x1, y1, w, h))
    return boxes


def pct(v, p):
    v = sorted(v)
    if not v:
        return 0
    return v[min(len(v) - 1, int(p * (len(v) - 1)))]   # nearest-rank: p*(n-1), evita sempre cair no maximo


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "dataset_yolo_assinaturas"
    split = sys.argv[2] if len(sys.argv) > 2 else "train"
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 16

    imgs = sorted(glob.glob(os.path.join(root, "images", split, "*.jpg")))
    if not imgs:
        print("Nenhuma imagem em", os.path.join(root, "images", split))
        return
    outdir = os.path.join(root, "_overlay_" + split)
    os.makedirs(outdir, exist_ok=True)

    widths, heights, per_img = [], [], []
    nimg = nbox = neg = tiny = oob = malformed = 0
    for ip in imgs:
        lp = ip.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep).rsplit(".", 1)[0] + ".txt"
        with Image.open(ip) as im:
            W, H = im.size
        bxs = load_boxes(lp, W, H)
        nimg += 1
        cnt = 0
        for b in bxs:
            if b[0] == "BAD":
                malformed += 1; continue
            _c, x0, y0, x1, y1, w, h = b
            cnt += 1; nbox += 1
            bw, bh = x1 - x0, y1 - y0
            widths.append(bw); heights.append(bh)
            if bw < 10 or bh < 8:
                tiny += 1
            if x0 < -1 or y0 < -1 or x1 > W + 1 or y1 > H + 1 or w <= 0 or h <= 0:
                oob += 1
        per_img.append(cnt)
        if cnt == 0:
            neg += 1

    rnd = random.Random(0)
    sample = imgs[:]
    rnd.shuffle(sample)
    for ip in sample[:n]:
        lp = ip.replace(os.sep + "images" + os.sep, os.sep + "labels" + os.sep).rsplit(".", 1)[0] + ".txt"
        im = Image.open(ip).convert("RGB")
        W, H = im.size
        d = ImageDraw.Draw(im)
        for b in load_boxes(lp, W, H):
            if b[0] == "BAD":
                continue
            _c, x0, y0, x1, y1, _w, _h = b
            d.rectangle([x0, y0, x1, y1], outline=(255, 0, 0), width=3)
        im.save(os.path.join(outdir, os.path.basename(ip)))

    print("=" * 60)
    print("RELATORIO  ->  %s / %s" % (root, split))
    print("imagens=%d  caixas=%d  negativos(label vazio)=%d  caixas/img(med)=%.2f"
          % (nimg, nbox, neg, sum(per_img) / max(1, nimg)))
    if widths:
        print("largura px: min=%.0f p10=%.0f mediana=%.0f p90=%.0f max=%.0f"
              % (min(widths), pct(widths, .1), st.median(widths), pct(widths, .9), max(widths)))
        print("altura  px: min=%.0f p10=%.0f mediana=%.0f p90=%.0f max=%.0f"
              % (min(heights), pct(heights, .1), st.median(heights), pct(heights, .9), max(heights)))
    print("caixas minusculas (<10x8 px) = %d (%.1f%%)" % (tiny, 100 * tiny / max(1, nbox)))
    print("caixas fora do quadro/degeneradas = %d   labels malformados = %d" % (oob, malformed))
    print("overlays salvos em:", outdir)
    print("=" * 60)


if __name__ == "__main__":
    main()
