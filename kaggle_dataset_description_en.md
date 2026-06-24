# 🖋️ Signature Detection in Documents — Synthetic Dataset (YOLO)

A **synthetic, training-ready** dataset in **YOLO (Ultralytics)** format for **detecting handwritten signatures in documents**. It contains **70,000 images** of realistic documents (contracts, attendance sheets, receipts, bank checks, timesheets and more) in **6 languages**, each signature already annotated with its **bounding box** — and, most importantly, **with no data leakage** between train, validation and test.

> Documents that look **genuinely scanned/photographed** — skewed, crumpled, stained, with letterheads, stamps and watermarks — to train a detector that works in the real world.

---

## 📦 What's inside

| | |
|---|---|
| **Images** | 70,000 — **50,000 train · 10,000 val · 10,000 test** |
| **Format** | YOLO / Ultralytics (`images/` + `labels/` + `data.yaml`) |
| **Classes** | 1 — `assinatura` (signature) |
| **Label** | `class cx cy w h` (normalized); an **empty `.txt` = negative example** |
| **Languages** | 🇧🇷 PT · 🇺🇸 EN · 🇪🇸 ES · 🇨🇳 ZH · 🇫🇷 FR · 🇩🇪 DE |
| **Resolution** | varied (11 paper formats: A4, Letter, Legal, A5, A3, A6, half-letter, square, receipt, card, …) |

Files come as **`.zip` shards per split** (e.g. `train_000.zip`, `val_000.zip`, …). Just extract them all into the **same root** to rebuild `images/{split}/…` and `labels/{split}/…`, and use the included `data.yaml`. **Also works with RT-DETR / DETR** by converting the YOLO labels to COCO.

---

## 🏗️ How it was made

The **real signatures** come from **3 public Kaggle datasets** (the **NFI** and **CEDAR** styles — credits at the bottom). A **custom Python generator** (Pillow + Faker + num2words) builds every document from scratch:

1. **Extracts only the ink stroke** of each real signature — estimates the paper level by percentile, removes the white/light background and keeps just the ink as an anti-aliased transparency mask. The stroke is **normalized** (a faint/pencil signature becomes solid ink — it never disappears).
2. **Recolors** the ink in **18 pen colors**, with **opacity from a normal distribution around 80%** (a **50%** floor — never invisible) and slight ink bleed.
3. **Lays out a synthetic document** (1 of **13 types**) with **genuinely realistic text** — real legal clauses, formatted tax IDs, amounts and dates spelled out (**not *Lorem ipsum***), across 6 languages, on 19 paper colors, 11 textures and 11 formats.
4. **"Stamps" the signatures** in the right spots (signature lines, fields, table cells) and records each **exact bounding box**.
5. **Applies scanner/photo degradations**: skew, **perspective** (tilted photo), crumple, fold, tear, yellowing, stains, photocopy, chromatic aberration, noise, motion blur, low quality (JPEG), light burst and more — with boxes **recomputed geometrically** under skew and perspective.

Everything is **reproducible** (same seed → same dataset, byte-for-byte), generated **in parallel**, with **content dedup** and an **automatic leakage check** on every run.

---

## 🔒 No data leakage — taken seriously

Signature detectors often show **inflated** metrics due to leakage: the same signature (or its near-identical forgery) appears in both train **and** test. That **does not happen here**, thanks to **4 layers of protection**:

1. **Split by identity** — train/val/test is split by **signer**, not by image. No person appears in more than one split.
2. **Genuine and forged together** — a person's **real** signature and its **forgery** are nearly identical, so they always stay in the **same split**.
3. **Content dedup** — public sources reuse **the same signature under different numbers**; identical images are **merged** into a single identity (≈ half of the source images were duplicates).
4. **Identity by real writer** — when a folder label is just a "session", the true signer is taken from the file name.

Every run executes **automatic `assert`s** plus a **5-vector audit** (deterministic split, identity disjointness, genuine/forged together, exact duplicates, near-duplicates) — result: **zero leakage**. Your val/test metrics are **honest**.

---

## 🎨 Diversity (real robustness)

- **13 document types:** attendance sheets (horizontal, vertical, landscape, corporate training), dense contracts (up to ~15 clauses), forms, official letters, receipts, meeting minutes, receipt stamps, timesheets, declarations and **bank checks**.
- **Paper:** 19 colors · 11 textures · 11 formats/aspect ratios · portrait and landscape.
- **Ink:** 18 pen colors, variable opacity, light bleed.
- **Capture realism:** dozens of scanner/photo effects and physical defects (punch holes, staples, blots, erasures).
- **Negative examples:** a fraction of documents have **no signature at all** (empty label) → fewer false positives.
- **"Pristine" subset:** part of the data is clean, sharp and highly legible, mixed with the degraded part.

---

## ✅ Why use this dataset

- 🎯 **Training-ready** — YOLO format + `data.yaml`, zero preprocessing.
- 📈 **Large and diverse** — 70k images, 6 languages, 13 document types, many paper formats.
- 🌍 **Generalizes to the real world** — scan/photo degradations make the model robust to photographed and low-quality scanned documents.
- 🔒 **Honest metrics** — no leakage, so val/test performance reflects real generalization.
- 🚫 **Fewer false positives** — built-in negative examples.
- 🔁 **Reproducible and auditable** — deterministic, verified pipeline.
- 🕵️ **No real personal data** — names, tax IDs, amounts and dates are **fictional** (generated); the signatures come from **public research** datasets.

**Use cases:** signature detection in documents, signature-presence verification, document automation/RPA, KYC/compliance, archive digitization.

---

## 🚀 How to use (Ultralytics YOLO)

```bash
pip install ultralytics
# extract the .zip shards into the same root and point to data.yaml
yolo detect train data=data.yaml model=yolo11n.pt epochs=50 imgsz=1024
```

```yaml
# data.yaml (included)
train: images/train
val:   images/val
test:  images/test
nc: 1
names: [assinatura]   # the single "signature" class
```

---

## 📜 License

Released under the **MIT License** — free to use, including commercially, keeping the copyright notice. The synthetic documents, layouts, texts, degradations, labels and the generation pipeline are my own work.

> The **original signatures** remain under the terms of their respective authors/datasets (links below) — please review them for your use case. No real personal data is included: names, tax IDs, amounts and dates in the documents are **fictional**, generated by software.

## 🙏 Credits — thanks to the signature authors

This work was only possible thanks to those who collected and publicly shared the signatures. All credit for the source signatures goes to:

- **[divyanshrai](https://www.kaggle.com/divyanshrai)** — [Handwritten Signatures](https://www.kaggle.com/datasets/divyanshrai/handwritten-signatures) *(NFI style)*.
- **[robinreni](https://www.kaggle.com/robinreni)** — [Signature Verification Dataset](https://www.kaggle.com/datasets/robinreni/signature-verification-dataset) *(CEDAR style)*.
- **[mallapraveen](https://www.kaggle.com/mallapraveen)** — [Signature Matching](https://www.kaggle.com/datasets/mallapraveen/signature-matching) *(CEDAR style)*.

These collections derive from classic handwritten-signature research datasets — notably the **CEDAR Signature Database** (University at Buffalo) and **NFI/forensic**-style data — which I also gratefully acknowledge.

*Built with a custom Python pipeline (Pillow + Faker + num2words): document generation, ink extraction and labeling.*
