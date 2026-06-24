# -*- coding: utf-8 -*-
"""
============================================================================
 GERADOR DE DATASET YOLO PARA DETECCAO DE ASSINATURAS EM DOCUMENTOS
============================================================================

O que este script faz
----------------------
1. Pega as assinaturas manuscritas do dataset do Kaggle
   "divyanshrai/handwritten-signatures" (baixa automaticamente via kagglehub,
   ou usa uma pasta local que voce ja tenha).
2. Para cada assinatura: REMOVE o fundo branco/claro e mantem APENAS o traco
   (a tinta), gerando uma "mascara de tinta" com transparencia (anti-aliasada).
3. Recoloriza a tinta em varias cores de caneta (preta, azul, vermelha, verde,
   rosa, roxa...) com diferentes OPACIDADES, rotacoes e escalas.
4. Gera DOCUMENTOS sinteticos variados (listas de presenca horizontal e
   vertical, contratos, formularios, cartas, recibos, atas) em varios IDIOMAS
   (portugues, ingles, espanhol, CHINES, frances, alemao), com fontes e
   estilos diversos, e "carimba" as assinaturas em locais fixos do documento.
5. Salva tudo no formato YOLO (Ultralytics): pastas images/ e labels/ com
   subpastas train/ val/ test/, mais um data.yaml.

GARANTIA DE NAO-VAZAMENTO
-------------------------
O split (treino/validacao/teste) e feito por IDENTIDADE da assinatura
(os 3 ultimos digitos ZZZ do padrao NFI-XXXYYZZZ). Assim, NENHUMA assinatura
de uma mesma pessoa aparece em mais de um split.

Como usar
---------
1. pip install -r requirements.txt
2. Edite o dicionario CONFIG abaixo (quantidades, tipos, idiomas, cores...).
3. python gerar_dataset_assinaturas.py
   (ou:  python gerar_dataset_assinaturas.py --smoke   para um teste rapido)

Requer um token do Kaggle em ~/.kaggle/kaggle.json caso use download automatico.
============================================================================
"""

import os
import re
import io
import copy
import math
import glob
import json
import random
import argparse
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps, ImageEnhance, ImageChops

import conteudo_juridico as CJ   # textos juridicos/formatacao realista (modulo irmao)

# ===========================================================================
#  CONFIGURACAO  --  EDITE AQUI
# ===========================================================================
CONFIG = {
    # ---- Fonte das assinaturas -------------------------------------------
    # Pode ser:
    #   - uma lista de pastas locais (relativas ao script ou absolutas), OU
    #   - uma string com um caminho, OU
    #   - None -> tenta detectar as pastas locais e, se nao achar, baixa do Kaggle.
    # Por padrao usa as pastas que estao DENTRO do projeto.
    "local_dataset_dir": ["Dataset_Signature_Final", "sample_Signature", "sign_data", "custom"],
    "signature_kinds": "both",            # "genuine" | "forged" | "both"
    "dedup_signatures": True,             # ANTI-LEAKAGE: funde identidades c/ imagens identicas + remove duplicatas

    # ---- Saida ------------------------------------------------------------
    "output_dir": "dataset_yolo_assinaturas",
    "image_ext": ".jpg",                  # extensao das imagens geradas
    "image_quality": 90,                  # qualidade JPEG
    "class_names": ["assinatura"],        # classes YOLO (so 1 aqui)

    # ---- Split por IDENTIDADE da assinatura (sem vazamento) ----------------
    "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},

    # ---- QUANTIDADE de documentos a gerar por split -----------------------
    "num_docs": {"train": 600, "val": 120, "test": 120},

    # ---- TIPOS de documento e seus pesos (probabilidade relativa) ---------
    # Coloque 0 para desativar um tipo.
    "doc_types": {
        "lista_presenca_horizontal": 3,
        "lista_presenca_vertical":   2,
        "lista_presenca_paisagem":   2,
        "lista_presenca_treinamento": 3,
        "contrato":                  3,
        "formulario":                2,
        "carta_oficial":             1,
        "recibo":                    1,
        "ata_reuniao":               1,
        "carimbo_recebimento":       2,
        "folha_ponto":               2,
        "declaracao":                2,
        "cheque":                    2,
    },

    # ---- IDIOMAS e pesos --------------------------------------------------
    "languages": {
        "pt_BR": 4,
        "en_US": 2,
        "es_ES": 1,
        "zh_CN": 2,     # chines
        "fr_FR": 1,
        "de_DE": 1,
    },

    # ---- Quantas assinaturas por documento (docs "de uma assinatura") -----
    # Vale para contrato/formulario/carta/recibo/ata.
    "signatures_per_doc": {"min": 1, "max": 3},

    # ---- Densidade do documento (uns bem cheios, outros bem vazios) -------
    "density_weights": {"vazio": 1, "medio": 2, "cheio": 2, "lotado": 1},

    # ---- Documentos NEGATIVOS (sem nenhuma assinatura) --------------------
    # Fracao de documentos gerados em branco/nao-assinados. Servem de exemplos
    # negativos (label vazio) e reduzem falsos positivos do detector.
    "negative_fraction": 0.08,

    # ---- Fracao "PERFEITA" / pristine -------------------------------------
    # Subconjunto LIMPO: nitido, bem legivel, papel bonito e tinta forte, SEM
    # degradacoes (scan/ruido/manchas/dobra/etc.). Gerado junto da parte aleatoria.
    "pristine_fraction": 0.18,

    # ---- Listas de presenca: linhas e fracao assinada ---------------------
    "list_rows": {"min": 8, "max": 22},
    "list_signed_fraction": {"min": 0.5, "max": 1.0},

    # ---- CORES de caneta (RGB) e pesos ------------------------------------
    "pen_colors": {
        "preta":           ((18, 18, 22),    6),
        "azul":            ((22, 45, 150),   6),
        "azul_escuro":     ((10, 22, 80),    3),
        "azul_bic":        ((30, 60, 170),   3),
        "vermelha":        ((170, 28, 32),   2),
        "vermelho_escuro": ((120, 20, 24),   1),
        "verde":           ((22, 110, 50),   1),
        "verde_escuro":    ((18, 70, 40),    1),
        "rosa":            ((205, 45, 120),  1),
        "roxa":            ((95, 40, 145),   1),
        "marrom":          ((90, 55, 30),    1),
        "laranja":         ((205, 105, 25),  1),
        "turquesa":        ((20, 120, 130),  1),
        "grafite":         ((72, 74, 80),    2),   # lapis/grafite cinza
        "magenta":         ((180, 30, 110),  1),
        "azul_royal":      ((30, 55, 130),   2),
        "vinho":           ((110, 30, 55),   1),
        "sepia_tinta":     ((110, 80, 50),   1),   # tinta marrom-sepia
    },
    "color_jitter": 16,                   # variacao aleatoria por canal (+/-)

    # ---- OPACIDADE da tinta (MINIMO 40%; nunca fica quase invisivel) -------
    # Opacidade da tinta: distribuicao NORMAL em torno de 'mean' (0.80), recortada em
    # [min, max]. Piso absoluto de 50% (assinatura nunca fica quase invisivel).
    "opacity_range": {"min": 0.50, "max": 1.0, "mean": 0.80, "std": 0.12},

    # ---- Augmentacao geometrica da assinatura -----------------------------
    # A MESMA assinatura e reutilizada dentro do split, sempre com cor,
    # opacidade, ANGULO e ASPECTO diferentes -> diversidade sem vazamento.
    "rotation_range_deg": {"min": -12, "max": 12},
    "scale_jitter": {"min": 0.80, "max": 1.25},
    "aspect_jitter": {"min": 0.82, "max": 1.18},   # estica largura/altura independente

    # ---- Pagina: FORMATOS de papel (retrato ~150 DPI, px) e pesos ---------
    # Diversos tamanhos/proporcoes/formatos. A orientacao (retrato/paisagem) e
    # decidida depois (troca largura<->altura); o lado menor e a largura no retrato.
    "paper_formats": {
        "A4":         ((1240, 1754), 8),   # 210x297 mm (mais comum)
        "carta":      ((1275, 1650), 4),   # US Letter
        "oficio":     ((1276, 1950), 2),   # Oficio
        "legal":      ((1275, 2100), 2),   # US Legal (alto)
        "A5":         ((874, 1240),  3),   # metade do A4
        "A3":         ((1754, 2480), 1),   # grande
        "A6":         ((620, 874),   1),   # pequeno
        "meia_carta": ((825, 1275),  1),   # half letter
        "quadrado":   ((1300, 1300), 1),   # quadrado
        "cupom":      ((620, 1500),  1),   # estreito (cupom/recibo)
        "ficha":      ((1000, 700),  1),   # ficha/cartao (proporcao larga)
    },
    "page_sizes": [(1240, 1754), (1754, 1240)],   # fallback (se paper_formats vazio)
    "landscape_prob": 0.32,               # prob. de paisagem (qdo o template permite)

    # ---- Fontes (Windows) -------------------------------------------------
    "fonts_dir": r"C:\Windows\Fonts",

    # ---- Realismo do papel / documento ------------------------------------
    "paper_noise": 6.0,                   # desvio do ruido gaussiano (0 desliga)
    "letterhead_prob": 0.55,              # prob. de cabecalho com logo/timbre
    "footer_prob": 0.45,                  # prob. de rodape com numero do documento
    "stamp_prob": 0.22,                   # prob. de carimbo/selo (DISTRATOR, nao e assinatura)
    "brand_mark_prob": 0.30,              # prob. de logo/marca FAKE em algum ponto do doc
    "watermark_prob": 0.22,               # prob. de marca d'agua ao fundo
    "crumple_prob": 0.30,                 # prob. de textura amassada
    "crumple_strength": [0.10, 0.22],     # intensidade do amassado
    "yellowing_prob": 0.18,               # papel amarelado/envelhecido
    "stain_prob": 0.16,                   # manchas (algo derramado/caido em cima)
    "torn_prob": 0.10,                    # papel rasgado (borda recortada)
    "fold_prob": 0.18,                    # papel DOBRADO (vinco com sombra)
    "finish_prob": 0.35,                  # acabamento do papel: brilhoso OU fosco
    "scratch_prob": 0.18,                 # riscos/rabiscos/rasuras (strike, X, corretivo)
    "defect_prob": 0.22,                  # defeitos fisicos: furos, grampo, borrao, poeira
    "bc_prob": 0.40,                      # jitter de BRILHO e CONTRASTE
    "lightburst_prob": 0.12,              # ESTOURO DE LUZ (superexposicao)
    "color_cast_prob": 0.22,              # dominante de cor (scanner quente/frio/esverdeado)
    "saturation_prob": 0.25,              # jitter de saturacao
    "sepia_prob": 0.06,                   # tom sepia (foto antiga)
    "photocopy_prob": 0.10,               # fotocopia (alto contraste + estrias de toner)
    "chroma_prob": 0.12,                  # aberracao cromatica (franjas RGB de lente)
    "banding_prob": 0.10,                 # bandas/estrias de fotocopiadora
    "speckle_prob": 0.12,                 # ruido sal-e-pimenta
    "ink_feather_prob": 0.30,             # tinta levemente espalhada (bleed) na assinatura

    # ---- COR do papel (varias opcoes, com pesos) --------------------------
    "paper_colors": {
        "branco":       ((253, 253, 252), 5),
        "off_white":    ((250, 249, 244), 4),
        "creme":        ((248, 244, 233), 3),
        "reciclado":    ((237, 231, 216), 2),
        "cinza":        ((238, 239, 241), 2),
        "azulado":      ((244, 247, 251), 2),
        "envelhecido":  ((245, 239, 219), 2),
        "kraft":        ((214, 188, 150), 1),
        "rosa_claro":   ((250, 240, 242), 1),
        "verde_claro":  ((238, 247, 238), 1),
        "amarelo":      ((252, 246, 210), 1),   # bloco amarelo (legal pad)
        "lilas":        ((244, 240, 250), 1),
        "jornal":       ((228, 224, 212), 1),   # newsprint
        "azul_papel":   ((226, 235, 245), 1),
        "bege":         ((240, 230, 210), 1),
        "salmao":       ((250, 235, 228), 1),
        "azul_gelo":    ((232, 240, 246), 1),
        "marfim":       ((253, 250, 238), 1),
        "verde_menta":  ((232, 246, 240), 1),
    },
    # ---- TEXTURA do papel (varias opcoes, com pesos) ----------------------
    "paper_textures": {
        "liso": 6, "pautado": 3, "quadriculado": 2, "pontilhado": 1,
        "milimetrado": 1, "fibras": 2, "manchas": 2, "margem": 1, "vinco": 1,
        "notebook": 1, "parchment": 1,
    },

    # ---- Efeitos de DIGITALIZACAO / FOTO / BAIXA QUALIDADE -----------------
    "scan": {
        "skew_prob": 0.70,                # prob. de pagina inclinada (scan torto)
        "skew_max_deg": 2.8,              # inclinacao maxima em graus (+/-)
        "perspective_prob": 0.45,         # prob. de distorcao de perspectiva (foto inclinada)
        "perspective_max": 0.06,          # intensidade maxima da perspectiva
        "shadow_prob": 0.30,              # vinheta/sombra de scanner
        "edge_prob": 0.18,                # borda escura do scanner
        "grayscale_prob": 0.18,           # scan em tons de cinza
        "blur_prob": 0.30,                # leve desfoque
        "motion_blur_prob": 0.15,         # desfoque de MOVIMENTO (foto tremida)
        "lowquality_prob": 0.25,          # baixa qualidade (downscale -> upscale)
        "lowquality_scale": [0.50, 0.78], # fracao do downscale (>=0.50 nao apaga tracos finos)
        "jpeg_prob": 0.22,                # artefatos de compressao JPEG
        "jpeg_quality": [18, 45],         # faixa de qualidade do JPEG
    },

    # ---- Reprodutibilidade / robustez -------------------------------------
    "seed": 1234,
    "max_gen_retries": 6,                 # re-tenta se um template falhar (garante n_docs)
    "save_meta": True,                    # salva meta/<split>/<doc>.json (p/ o visualizador)

    # ---- Debug ------------------------------------------------------------
    "draw_debug_boxes": False,            # desenha as bounding boxes na imagem
}

# ===========================================================================
#  CONSTANTES INTERNAS
# ===========================================================================
LANCZOS = getattr(Image, "Resampling", Image).LANCZOS
BICUBIC = getattr(Image, "Resampling", Image).BICUBIC
IMG_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")

# Cache global de tinta extraida (path -> PIL "L" recortado) e de fontes.
_INK_CACHE = {}
_FONT_CACHE = {}
# Metadados do documento ATUAL (papel, fontes, efeitos, canetas...). Preenchido
# durante a geracao e salvo por imagem (para inspecao no visualizador).
_DOC_META = {}


# ===========================================================================
#  IDIOMAS: textos de interface por idioma
# ===========================================================================
LOCALES = {
    "pt_BR": {
        "faker": "pt_BR", "cjk": False,
        "attendance_titles": ["LISTA DE PRESENÇA", "LISTA DE PRESENÇA - REUNIÃO",
                              "REGISTRO DE PRESENÇA", "CONTROLE DE FREQUÊNCIA"],
        "form_titles": ["FORMULÁRIO DE CADASTRO", "REQUERIMENTO", "FICHA DE INSCRIÇÃO",
                        "TERMO DE AUTORIZAÇÃO"],
        "receipt_title": "RECIBO", "minutes_title": "ATA DE REUNIÃO",
        "letter_close": ["Atenciosamente,", "Cordialmente,", "Respeitosamente,"],
        "col_num": "Nº", "col_name": "Nome", "col_signature": "Assinatura",
        "label_date": "Data", "label_place": "Local", "label_event": "Evento",
        "label_name": "Nome", "label_id": "CPF", "label_role": "Cargo",
        "label_signature": "Assinatura", "label_amount": "Valor",
        "letter_body": "Prezados senhores, vimos por meio desta comunicar o que segue. ",
        "present_label": "Presentes:",
    },
    "en_US": {
        "faker": "en_US", "cjk": False,
        "attendance_titles": ["ATTENDANCE LIST", "SIGN-IN SHEET", "ATTENDANCE SHEET",
                              "MEETING ATTENDANCE"],
        "form_titles": ["REGISTRATION FORM", "APPLICATION FORM", "ENROLLMENT FORM",
                        "AUTHORIZATION FORM"],
        "receipt_title": "RECEIPT", "minutes_title": "MEETING MINUTES",
        "letter_close": ["Sincerely,", "Best regards,", "Respectfully,"],
        "col_num": "No.", "col_name": "Name", "col_signature": "Signature",
        "label_date": "Date", "label_place": "Place", "label_event": "Event",
        "label_name": "Name", "label_id": "ID", "label_role": "Title",
        "label_signature": "Signature", "label_amount": "Amount",
        "letter_body": "Dear Sir or Madam, we are writing to inform you of the following. ",
        "present_label": "Present:",
    },
    "es_ES": {
        "faker": "es_ES", "cjk": False,
        "attendance_titles": ["LISTA DE ASISTENCIA", "HOJA DE FIRMAS", "REGISTRO DE ASISTENCIA",
                              "CONTROL DE ASISTENCIA"],
        "form_titles": ["FORMULARIO DE REGISTRO", "SOLICITUD", "FICHA DE INSCRIPCIÓN"],
        "receipt_title": "RECIBO", "minutes_title": "ACTA DE REUNIÓN",
        "letter_close": ["Atentamente,", "Cordialmente,", "Un cordial saludo,"],
        "col_num": "Nº", "col_name": "Nombre", "col_signature": "Firma",
        "label_date": "Fecha", "label_place": "Lugar", "label_event": "Evento",
        "label_name": "Nombre", "label_id": "DNI", "label_role": "Cargo",
        "label_signature": "Firma", "label_amount": "Importe",
        "letter_body": "Estimados señores, por la presente les comunicamos lo siguiente. ",
        "present_label": "Asistentes:",
    },
    "zh_CN": {
        "faker": "zh_CN", "cjk": True,
        "attendance_titles": ["签到表", "出席名单", "会议签到表", "考勤表"],
        "form_titles": ["登记表", "申请表", "报名表", "授权书"],
        "receipt_title": "收据", "minutes_title": "会议纪要",
        "letter_close": ["此致敬礼", "顺颂商祺", "谨启"],
        "col_num": "序号", "col_name": "姓名", "col_signature": "签名",
        "label_date": "日期", "label_place": "地点", "label_event": "活动",
        "label_name": "姓名", "label_id": "证件号", "label_role": "职务",
        "label_signature": "签名", "label_amount": "金额",
        "letter_body": "尊敬的先生/女士，现就有关事项通知如下。",
        "present_label": "出席人员：",
    },
    "fr_FR": {
        "faker": "fr_FR", "cjk": False,
        "attendance_titles": ["LISTE DE PRÉSENCE", "FEUILLE D'ÉMARGEMENT", "REGISTRE DE PRÉSENCE"],
        "form_titles": ["FORMULAIRE D'INSCRIPTION", "DEMANDE", "FICHE D'INSCRIPTION"],
        "receipt_title": "REÇU", "minutes_title": "COMPTE RENDU DE RÉUNION",
        "letter_close": ["Cordialement,", "Veuillez agréer mes salutations,", "Bien à vous,"],
        "col_num": "N°", "col_name": "Nom", "col_signature": "Signature",
        "label_date": "Date", "label_place": "Lieu", "label_event": "Événement",
        "label_name": "Nom", "label_id": "ID", "label_role": "Fonction",
        "label_signature": "Signature", "label_amount": "Montant",
        "letter_body": "Madame, Monsieur, nous vous informons par la présente de ce qui suit. ",
        "present_label": "Présents :",
    },
    "de_DE": {
        "faker": "de_DE", "cjk": False,
        "attendance_titles": ["ANWESENHEITSLISTE", "TEILNEHMERLISTE", "UNTERSCHRIFTENLISTE"],
        "form_titles": ["ANMELDEFORMULAR", "ANTRAG", "REGISTRIERUNGSFORMULAR"],
        "receipt_title": "QUITTUNG", "minutes_title": "SITZUNGSPROTOKOLL",
        "letter_close": ["Mit freundlichen Grüßen,", "Hochachtungsvoll,", "Beste Grüße,"],
        "col_num": "Nr.", "col_name": "Name", "col_signature": "Unterschrift",
        "label_date": "Datum", "label_place": "Ort", "label_event": "Veranstaltung",
        "label_name": "Name", "label_id": "ID", "label_role": "Funktion",
        "label_signature": "Unterschrift", "label_amount": "Betrag",
        "letter_body": "Sehr geehrte Damen und Herren, hiermit teilen wir Ihnen Folgendes mit. ",
        "present_label": "Anwesend:",
    },
}


# ===========================================================================
#  UTILIDADES GERAIS
# ===========================================================================
def pick_weighted(rng, mapping):
    """Escolhe uma chave de {chave: peso} proporcional ao peso."""
    items = [(k, w) for k, w in mapping.items() if w > 0]
    keys = [k for k, _ in items]
    weights = [w for _, w in items]
    return rng.choices(keys, weights=weights, k=1)[0]


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def rand_range(rng, d):
    """d = {'min':.., 'max':..} -> float aleatorio."""
    return rng.uniform(d["min"], d["max"])


# ===========================================================================
#  FONTES
# ===========================================================================
_CMAP_CACHE = {}

def _font_codepoints(path):
    """Conjunto de code points cobertos pela fonte (cache). Requer fontTools;
    em caso de erro/ausencia, propaga a excecao p/ o chamador tratar (fallback)."""
    if path in _CMAP_CACHE:
        return _CMAP_CACHE[path]
    from fontTools.ttLib import TTFont, TTCollection
    cps = set()
    try:
        faces = (TTCollection(path).fonts if path.lower().endswith(".ttc")
                 else [TTFont(path, fontNumber=0, lazy=True)])
        for tt in faces:
            for t in tt["cmap"].tables:
                cps.update(t.cmap.keys())
    except Exception:
        cps = set()
    _CMAP_CACHE[path] = cps
    return cps


class FontProvider:
    """Descobre e fornece fontes do Windows/Linux, separadas por categoria."""

    def __init__(self, fonts_dir):
        self.dir = fonts_dir
        self.cjk = self._exist(["msyh.ttc", "msyhbd.ttc", "simsun.ttc", "simhei.ttf",
                                "ARIALUNI.TTF", "simkai.ttf", "Deng.ttf"])
        self.serif = self._exist(["times.ttf", "timesbd.ttf", "georgia.ttf", "constan.ttf",
                                  "cambria.ttc", "BOOKOS.TTF", "GARA.TTF"])
        self.sans = self._exist(["arial.ttf", "arialbd.ttf", "calibri.ttf", "calibrib.ttf",
                                  "segoeui.ttf", "tahoma.ttf", "verdana.ttf", "ARIALN.TTF"])
        self.hand = self._exist(["Inkfree.ttf", "segoepr.ttf", "segoesc.ttf", "comic.ttf",
                                  "Gabriola.ttf", "BRADHITC.TTF", "FREESCPT.TTF",
                                  "MISTRAL.TTF", "PRISTINA.TTF", "ITCKRIST.TTF"])
        # Cross-plataforma (Linux/Mac, ex.: Colab): se NENHUMA fonte do Windows foi
        # encontrada, descobre recursivamente e classifica por palavra-chave do nome.
        if not (self.sans or self.serif or self.hand or self.cjk):
            self._discover_unix()
        # Fallbacks: nunca deixar uma lista vazia.
        self.sans = self.sans or self._any_ttf()
        self.serif = self.serif or self.sans
        self.hand = self.hand or self.sans
        self.cjk = self.cjk or self.sans
        self.body_pool = self.sans + self.serif

    def _exist(self, names):
        out = []
        for n in names:
            p = os.path.join(self.dir, n)
            if os.path.exists(p):
                out.append(p)
        return out

    def _all_fonts(self):
        found = []
        for ext in ("*.ttf", "*.otf", "*.ttc"):
            found += glob.glob(os.path.join(self.dir, "**", ext), recursive=True)
        return sorted(set(found))

    def _any_ttf(self):
        found = self._all_fonts()
        return found[:8] if found else []

    def _discover_unix(self):
        """Classifica fontes Linux/Mac por palavra-chave do nome + VALIDACAO por glifo."""
        low = [(f, os.path.basename(f).lower()) for f in self._all_fonts()]
        def match(keys):
            return [f for f, n in low if any(k in n for k in keys)]
        # CJK: nomes ESPECIFICOS (evita 'gothic'/'ming'/'song'/'sim' que pegam scripts antigos)
        self.cjk = match(["cjk", "notosanssc", "notosanstc", "notosanshk", "notosansjp",
                          "notosanskr", "notoserifcjk", "sourcehan", "wqy", "wenquanyi",
                          "droidsansfallback", "unifont", "fandol", "hanazono", "mincho",
                          "msyh", "msjh", "simsun", "simhei", "simkai", "mingliu", "songti",
                          "fangsong", "kaiti", "yahei", "heiti", "pingfang", "stsong", "stheiti"])
        self.hand = match(["caveat", "dancing", "pacifico", "handlee", "sacramento", "satisfy",
                           "greatvibes", "comic", "brush", "script", "segoepr", "hand",
                           "shadows", "indie", "patrick", "kalam", "cookie"])
        self.serif = match(["serif", "times", "georgia", "roman", "minion", "garamond", "book",
                            "ptserif", "liberationserif", "dejavuserif", "notoserif"])
        self.sans = match(["sans", "arial", "calibri", "helvetica", "verdana", "tahoma", "roboto",
                           "ubuntu", "opensans", "lato", "dejavusans", "liberationsans", "notosans"])
        cjkset = set(self.cjk)                         # CJK (ex.: 'NotoSansCJK') nao polui latinas
        self.serif = [f for f in self.serif if f not in cjkset]
        self.sans = [f for f in self.sans if f not in cjkset]
        self.hand = [f for f in self.hand if f not in cjkset]
        # VALIDACAO POR GLIFO (fontTools): tira fontes de script (Thai/Gothic/Devanagari...)
        # dos pools latinos (sem 'A'/'a'/'o') e mantem em CJK so quem tem o glifo chines.
        try:
            lat = lambda f: {0x41, 0x61, 0x6F} <= _font_codepoints(f)   # A, a, o
            self.sans = [f for f in self.sans if lat(f)] or self.sans
            self.serif = [f for f in self.serif if lat(f)] or self.serif
            self.hand = [f for f in self.hand if lat(f)] or self.hand
            _cjkv = [f for f in self.cjk if 0x4E2D in _font_codepoints(f)]   # 'zhong'
            if _cjkv:
                self.cjk = _cjkv
        except Exception:
            pass                                       # sem fontTools: mantem classificacao por nome

    def get(self, path, size):
        key = (path, int(size))
        if key not in _FONT_CACHE:
            try:
                _FONT_CACHE[key] = ImageFont.truetype(path, int(size))
            except Exception:
                _FONT_CACHE[key] = ImageFont.load_default()
        return _FONT_CACHE[key]

    def pick(self, rng, category, size, cjk=False):
        """category: 'body' | 'serif' | 'sans' | 'hand' | 'title'."""
        if cjk:
            pool = self.cjk
        elif category == "hand":
            pool = self.hand
        elif category == "serif":
            pool = self.serif
        elif category == "sans":
            pool = self.sans
        else:  # body / title
            pool = self.body_pool
        path = rng.choice(pool)
        return self.get(path, size)


# ===========================================================================
#  EXTRACAO DA TINTA (remove fundo, mantem o traco como alpha)
# ===========================================================================
def extract_ink(path, noise_floor=0.12, alpha_cut=12):
    """Le uma imagem de assinatura e retorna um PIL 'L' (alpha da tinta),
    recortado na caixa do traco. Valor alto = tinta forte. None se vazia."""
    if path in _INK_CACHE:
        return _INK_CACHE[path]
    try:
        im = Image.open(path).convert("L")
    except Exception:
        _INK_CACHE[path] = None
        return None
    a = np.asarray(im, dtype=np.float32)
    paper = float(np.percentile(a, 92))           # nivel do papel (claro)
    paper = max(paper, 1.0)
    ink = (paper - a) / paper                       # 0 no papel, ~1 na tinta escura
    np.clip(ink, 0.0, 1.0, out=ink)
    # Soft threshold: mata speckle fraco do scanner.
    ink = np.clip((ink - noise_floor) / (1.0 - noise_floor), 0.0, 1.0)
    alpha = (ink * 255.0).astype(np.uint8)
    # Normaliza o traco: o pico de tinta vai para ~255 (evita assinatura quase
    # invisivel quando o original e fraco/lapis). Limita o ganho p/ nao estourar ruido.
    nz = alpha[alpha > alpha_cut]
    if nz.size:
        hi = float(np.percentile(nz, 96))
        if hi > 1:
            scale = min(255.0 / hi, 4.0)
            alpha = np.clip(alpha.astype(np.float32) * scale, 0, 255).astype(np.uint8)
    ys, xs = np.where(alpha > alpha_cut)
    if len(xs) == 0:
        _INK_CACHE[path] = None
        return None
    x0, x1 = xs.min(), xs.max() + 1
    y0, y1 = ys.min(), ys.max() + 1
    crop = alpha[y0:y1, x0:x1]
    # Normaliza a ORIENTACAO: assinatura quase sempre e mais larga que alta. Se o
    # CONTEUDO ficou claramente VERTICAL (provavel imagem girada 90 graus), gira de
    # volta para a horizontal (forma canonica). Os templates rotacionam quando preciso.
    h, w = crop.shape[:2]
    if h > w * 1.5:
        crop = np.rot90(crop, k=1)
    cropped = Image.fromarray(np.ascontiguousarray(crop), mode="L")
    _INK_CACHE[path] = cropped
    return cropped


def colorize_ink(alpha_L, rgb, opacity, rng, jitter=14):
    """Transforma o alpha da tinta numa assinatura RGBA colorida."""
    r, g, b = rgb
    if jitter:
        r = clamp(r + rng.randint(-jitter, jitter), 0, 255)
        g = clamp(g + rng.randint(-jitter, jitter), 0, 255)
        b = clamp(b + rng.randint(-jitter, jitter), 0, 255)
    w, h = alpha_L.size
    rgba = Image.new("RGBA", (w, h), (r, g, b, 0))
    a = alpha_L.point(lambda v: int(v * opacity))
    rgba.putalpha(a)
    return rgba


def transform_signature(sig_rgba, rng, cfg, base_rotation=0.0):
    """Varia a MESMA assinatura: aspecto (estica x/y), depois rotaciona."""
    aj = cfg.get("aspect_jitter")
    if aj:
        sw, sh = sig_rgba.size
        nw = max(4, int(sw * rand_range(rng, aj)))
        nh = max(4, int(sh * rand_range(rng, aj)))
        if (nw, nh) != (sw, sh):
            sig_rgba = sig_rgba.resize((nw, nh), LANCZOS)
    ang = base_rotation + rng.uniform(cfg["rotation_range_deg"]["min"],
                                      cfg["rotation_range_deg"]["max"])
    if abs(ang) > 0.01:
        sig_rgba = sig_rgba.rotate(ang, expand=True, resample=BICUBIC)
    return sig_rgba


# ===========================================================================
#  BANCO DE ASSINATURAS (com split por identidade -> sem vazamento)
# ===========================================================================
# Padrao NFI-XXXYYZZZ (ou só XXXYYZZZ). XXX=mao, YY=amostra, ZZZ=identidade.
_NAME_RE = re.compile(r"(\d{3})(\d{2})(\d{3})(?=\D*$)")
# 'sign_data' (CEDAR-like): pasta da pessoa "049" (genuinas) e "049_forg" (falsas).
_SIGNDATA_DIR_RE = re.compile(r"^(\d{1,4})(_forg)?$")


def parse_signature_id(path):
    """Retorna (chave_identidade, genuina_bool) ou (None, None). A chave e prefixada pela
    ORIGEM ('nfi:' ou 'sd:') para evitar colisao de numeros entre datasets (sem vazamento)."""
    p = path.replace("\\", "/")
    parent = os.path.basename(os.path.dirname(p))
    mp = _SIGNDATA_DIR_RE.match(parent)            # pasta estilo CEDAR: 'NNN' ou 'NNN_forg'
    if mp:
        return ("sd:" + mp.group(1), mp.group(2) is None)
    stem = os.path.splitext(os.path.basename(p))[0]   # datasets NFI (identidade no nome)
    m = _NAME_RE.search(stem)
    if m:
        xxx, _yy, zzz = m.group(1), m.group(2), m.group(3)
        return ("nfi:" + zzz, xxx == zzz)
    return (None, None)


class SignatureBank:
    """Mantem as assinaturas de UM split e entrega tinta colorizada sob demanda."""

    def __init__(self, files, rng):
        self.files = list(files)
        self.rng = rng
        self.enabled = True   # quando False, get_signature() devolve None (doc negativo)

    def __len__(self):
        return len(self.files)

    def get_ink(self):
        """Retorna um PIL 'L' (alpha) de uma assinatura aleatoria, recortado."""
        for _ in range(8):
            path = self.rng.choice(self.files)
            ink = extract_ink(path)
            if ink is not None and min(ink.size) >= 6:
                return ink
        return None

    def get_signature(self, cfg, base_rotation=0.0):
        """Tinta -> cor + opacidade + rotacao. Retorna RGBA recortado ao conteudo."""
        if not self.enabled:           # documento negativo: nao assina nada
            return None
        ink = self.get_ink()
        if ink is None:
            return None
        color_name = pick_weighted(self.rng, {k: v[1] for k, v in cfg["pen_colors"].items()})
        rgb = cfg["pen_colors"][color_name][0]
        _pens = _DOC_META.setdefault("pen_colors", [])
        if color_name not in _pens:
            _pens.append(color_name)
        od = cfg["opacity_range"]
        lo, hi = od.get("min", 0.50), od.get("max", 1.0)
        if "mean" in od:                       # distribuicao NORMAL em torno da media (recorta em [lo,hi])
            opacity = self.rng.gauss(od["mean"], od.get("std", 0.12))
        else:                                  # uniforme (retrocompatibilidade)
            opacity = self.rng.uniform(lo, hi)
        opacity = max(clamp(opacity, lo, hi), 0.50)   # PISO de 50%: assinatura nunca fica quase invisivel
        sig = colorize_ink(ink, rgb, opacity, self.rng, cfg["color_jitter"])
        sig = transform_signature(sig, self.rng, cfg, base_rotation=base_rotation)
        if self.rng.random() < cfg.get("ink_feather_prob", 0):   # tinta espalhada (bleed/borrao leve)
            sig = sig.filter(ImageFilter.GaussianBlur(self.rng.uniform(0.4, 0.85)))
        # Restaura a opacidade PRETENDIDA (o feather/transform pode ter clareado o pico):
        # garante que o pico de alpha nunca caia abaixo da opacidade escolhida (>= 50%).
        a_ch = sig.split()[3]
        peak = a_ch.getextrema()[1]
        tgt = int(255 * opacity)
        if 0 < peak < tgt:
            sig.putalpha(a_ch.point(lambda v: min(255, int(v * tgt / peak))))
        # Garante tinta visivel: descarta se sobrou quase nada (sem caixa fantasma).
        a = np.asarray(sig.split()[3])
        if int((a > 40).sum()) < 30:
            return None
        return sig


def discover_signatures(roots, exclude_dir=None):
    """Varre uma ou mais pastas (recursivamente) atras de imagens de assinatura."""
    files = []
    for root in roots:
        for ext in IMG_EXTS:
            files += glob.glob(os.path.join(root, "**", "*" + ext), recursive=True)
            files += glob.glob(os.path.join(root, "**", "*" + ext.upper()), recursive=True)
    files = sorted(set(files))
    if exclude_dir:  # nunca incluir a pasta de saida do proprio dataset YOLO
        ex = os.path.abspath(exclude_dir)
        files = [f for f in files if not os.path.abspath(f).startswith(ex)]
    return files


def resolve_dataset_roots(cfg):
    """Decide de onde vem as assinaturas: pastas locais ou download do Kaggle."""
    here = os.path.dirname(os.path.abspath(__file__))

    def _resolve_one(p):
        if os.path.isdir(p):
            return os.path.abspath(p)
        alt = os.path.join(here, p)            # relativo ao script
        if os.path.isdir(alt):
            return alt
        return None

    ld = cfg.get("local_dataset_dir")
    if ld:
        entries = [ld] if isinstance(ld, str) else list(ld)
        roots = [r for r in (_resolve_one(e) for e in entries) if r]
        if roots:
            return roots

    # Auto-deteccao das pastas conhecidas ao lado do script.
    auto = [os.path.join(here, c) for c in ("Dataset_Signature_Final", "sample_Signature", "sign_data", "custom")]
    auto = [a for a in auto if os.path.isdir(a)]
    if auto:
        return auto

    # Fallback: baixar do Kaggle.
    print("[*] Pastas locais nao encontradas; baixando do Kaggle via kagglehub...")
    import kagglehub
    return [kagglehub.dataset_download("divyanshrai/handwritten-signatures")]


def _merge_dedup_by_content(groups):
    """ANTI-LEAKAGE: funde identidades (chaves) que compartilham uma imagem IDENTICA
    (mesmo conteudo, sha1) numa unica super-identidade, e remove copias byte-identicas
    (mantem 1). Datasets reais reusam/duplicam a MESMA assinatura sob numeros diferentes
    (ex.: Dataset_Signature_Final junta 4 sub-bases) -> sem isto, a mesma assinatura cairia
    em 2 splits. Retorna novos grupos {chave_raiz: [arquivos]} ja deduplicados."""
    import hashlib
    file_hash = {}
    hash_keys = defaultdict(set)                    # hash -> conjunto de chaves que o contem
    for k, fs in groups.items():
        for f in fs:
            try:
                with open(f, "rb") as fh:
                    h = hashlib.sha1(fh.read()).hexdigest()
            except Exception:
                h = "ERR:" + os.path.abspath(f)
            file_hash[f] = h
            hash_keys[h].add(k)
    parent = {k: k for k in groups}                 # union-find sobre as chaves
    def find(x):
        r = x
        while parent[r] != r:
            r = parent[r]
        while parent[x] != r:
            parent[x], x = r, parent[x]
        return r
    for h in sorted(hash_keys):                     # deterministico
        ks = sorted(hash_keys[h])
        for k in ks[1:]:
            ra, rb = find(ks[0]), find(k)
            if ra != rb:
                parent[ra] = rb
    merged = defaultdict(list)                       # reconstroi por componente, deduplicando
    seen = set()
    for k in sorted(groups):
        root = find(k)
        for f in groups[k]:
            h = file_hash[f]
            if h in seen:                            # ja temos 1 copia desse conteudo
                continue
            seen.add(h)
            merged[root].append(f)
    return merged


def build_signature_banks(cfg, rng):
    """Descobre, filtra, agrupa por identidade e divide em train/val/test."""
    roots = resolve_dataset_roots(cfg)
    print("[*] Pastas de assinaturas:")
    for r in roots:
        print("      -", r)

    files = discover_signatures(roots, exclude_dir=cfg["output_dir"])
    if not files:
        raise RuntimeError("Nenhuma imagem de assinatura encontrada em " + str(roots))

    # Agrupar por identidade ZZZ, aplicando filtro genuina/falsa.
    kind = cfg["signature_kinds"]
    groups = defaultdict(list)
    unparsed = 0
    for f in files:
        zzz, genuine = parse_signature_id(f)
        if zzz is None:
            # fallback: cada arquivo vira sua propria "identidade"
            groups["_" + os.path.basename(f)].append(f)
            unparsed += 1
            continue
        if kind == "genuine" and not genuine:
            continue
        if kind == "forged" and genuine:
            continue
        groups[zzz].append(f)

    # ANTI-LEAKAGE por CONTEUDO: funde chaves que compartilham imagens IDENTICAS e remove
    # duplicatas (rotulos de pessoa nao sao confiaveis entre sub-bases; a mesma assinatura
    # aparece sob numeros diferentes -> cairia em splits diferentes).
    if cfg.get("dedup_signatures", True):
        _bi, _bn = len(groups), sum(len(v) for v in groups.values())
        groups = _merge_dedup_by_content(groups)
        _an = sum(len(v) for v in groups.values())
        print("[*] Dedup/merge por conteudo: identidades %d->%d | imagens %d->%d (-%d duplicatas)"
              % (_bi, len(groups), _bn, _an, _bn - _an))

    ids = sorted(groups.keys())
    rng.shuffle(ids)
    n = len(ids)
    r = cfg["split_ratios"]
    n_train = int(round(n * r["train"]))
    n_val = int(round(n * r["val"]))
    train_ids = ids[:n_train]
    val_ids = ids[n_train:n_train + n_val]
    test_ids = ids[n_train + n_val:]

    banks = {}
    for name, idset in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
        fs = [f for i in idset for f in groups[i]]
        banks[name] = SignatureBank(fs, rng)

    print("[*] Identidades: %d | imagens: %d | nao-parseadas: %d"
          % (n, sum(len(v) for v in groups.values()), unparsed))
    print("[*] Split por identidade -> train=%d/%d  val=%d/%d  test=%d/%d (ids/imgs)"
          % (len(train_ids), len(banks["train"]),
             len(val_ids), len(banks["val"]),
             len(test_ids), len(banks["test"])))
    # Sanidade: garantir que nenhum arquivo aparece em 2 splits.
    s_tr = set(banks["train"].files); s_va = set(banks["val"].files); s_te = set(banks["test"].files)
    assert not (s_tr & s_va) and not (s_tr & s_te) and not (s_va & s_te), "VAZAMENTO de arquivo!"
    # Sanidade FORTE (genuina x falsa): a MESMA identidade nunca pode estar em 2 splits.
    # Genuina e falsa da mesma pessoa compartilham a chave (sd:NNN / nfi:ZZZ); este check
    # garante que uma assinatura REAL e sua FALSIFICACAO (muito parecidas) ficam no MESMO split.
    id_splits = defaultdict(set)
    for _name in ("train", "val", "test"):
        for _f in banks[_name].files:
            _k, _g = parse_signature_id(_f)
            id_splits[_k if _k else _f].add(_name)
    _leaked = [k for k, s in id_splits.items() if len(s) > 1]
    assert not _leaked, "VAZAMENTO genuina/falsa: identidade(s) em >1 split: %s" % _leaked[:5]
    return banks


# ===========================================================================
#  TEXTO: medicao e quebra de linha
# ===========================================================================
def text_w(draw, text, font):
    try:
        return draw.textlength(text, font=font)
    except Exception:
        b = draw.textbbox((0, 0), text, font=font)
        return b[2] - b[0]


def text_h(draw, text, font):
    b = draw.textbbox((0, 0), text or "Ag", font=font)
    return b[3] - b[1]


def wrap_text(draw, text, font, max_w, cjk=False):
    """Quebra texto em linhas que cabem em max_w."""
    lines = []
    if cjk:
        cur = ""
        for ch in text:
            if text_w(draw, cur + ch, font) <= max_w:
                cur += ch
            else:
                if cur:
                    lines.append(cur)
                cur = ch
        if cur:
            lines.append(cur)
    else:
        for para in text.split("\n"):
            words = para.split(" ")
            cur = ""
            for w in words:
                trial = (cur + " " + w).strip()
                if text_w(draw, trial, font) <= max_w:
                    cur = trial
                else:
                    if cur:
                        lines.append(cur); cur = ""
                    # palavra mais larga que a linha inteira: quebra por caractere
                    while len(w) > 1 and text_w(draw, w, font) > max_w:
                        cut = len(w)
                        while cut > 1 and text_w(draw, w[:cut], font) > max_w:
                            cut -= 1
                        lines.append(w[:cut]); w = w[cut:]
                    cur = w
            lines.append(cur)
    return lines


def draw_wrapped(draw, xy, text, font, max_w, fill, cjk=False, line_gap=1.35):
    x, y = xy
    lh = text_h(draw, "Ag", font) * line_gap
    for ln in wrap_text(draw, text, font, max_w, cjk=cjk):
        draw.text((x, y), ln, font=font, fill=fill)
        y += lh
    return y


def draw_justified(draw, xy, text, font, max_w, fill, cjk=False, line_gap=1.4, justify=True):
    """Como draw_wrapped, mas JUSTIFICA (distribui espacos) ate a margem direita.
    A ultima linha de cada paragrafo e textos CJK ficam alinhados a esquerda."""
    x0, y = xy
    lh = text_h(draw, "Ag", font) * line_gap
    lines = wrap_text(draw, text, font, max_w, cjk=cjk)
    for i, ln in enumerate(lines):
        words = ln.split(" ")
        last = (i == len(lines) - 1)
        if (not justify) or cjk or last or len(words) < 2:
            draw.text((x0, y), ln, font=font, fill=fill)
        else:
            base = sum(text_w(draw, w, font) for w in words)
            gap = (max_w - base) / (len(words) - 1)
            if gap <= 0:
                draw.text((x0, y), ln, font=font, fill=fill)
            else:
                cx = x0
                for w in words:
                    draw.text((cx, y), w, font=font, fill=fill)
                    cx += text_w(draw, w, font) + gap
        y += lh
    return y


def fit_text(draw, text, font, max_w):
    """Trunca o texto com reticencias se nao couber em max_w (evita vazar a celula)."""
    if text is None:
        return ""
    text = str(text)
    if text_w(draw, text, font) <= max_w:
        return text
    t = text
    while t and text_w(draw, t + "…", font) > max_w:
        t = t[:-1]
    return (t + "…") if t else text[:1]


def draw_bold(draw, xy, text, font, fill):
    """Emula negrito desenhando o texto sobreposto com leve deslocamento."""
    x, y = xy
    draw.text((x, y), text, font=font, fill=fill)
    draw.text((x + 1, y), text, font=font, fill=fill)


# ===========================================================================
#  PAPEL / PAGINA
# ===========================================================================
def make_page(cfg, rng, orientation="auto", fp=None, formal=False):
    """Cria a pagina (RGBA), o ImageDraw e (W,H).
    orientation: 'auto' | 'portrait' | 'landscape'. formal=True -> papel claro e
    textura sobria (contratos/cartas). Se fp for dado, pode desenhar marca d'agua."""
    if orientation == "landscape":
        landscape = True
    elif orientation == "portrait":
        landscape = False
    else:
        landscape = rng.random() < cfg["landscape_prob"]
    fmts = cfg.get("paper_formats")
    if fmts and any(v[1] > 0 for v in fmts.values()):   # robustez: dict vazio/None/todos-zero -> fallback
        fname = pick_weighted(rng, {k: v[1] for k, v in fmts.items()})
        a, b = fmts[fname][0]
    else:
        a, b = cfg["page_sizes"][0]; fname = "A4"
    short, long_ = (a, b) if a <= b else (b, a)     # lado menor = largura no retrato
    W, H = (long_, short) if landscape else (short, long_)
    _DOC_META["orientation"] = "paisagem" if landscape else "retrato"
    _DOC_META["paper_format"] = fname
    _DOC_META["page_size"] = [W, H]

    # COR do papel (varias opcoes ponderadas) + leve variacao por documento.
    palette = cfg["paper_colors"]
    if formal:   # documentos formais: papel claro
        light = {k: v for k, v in palette.items() if k in ("branco", "off_white", "creme", "azulado")}
        cname = pick_weighted(rng, {k: v[1] for k, v in (light or palette).items()})
    else:
        cname = pick_weighted(rng, {k: v[1] for k, v in palette.items()})
    col = palette[cname][0]
    jit = lambda c: clamp(int(c) + rng.randint(-3, 3), 0, 255)
    paper_rgb = (jit(col[0]), jit(col[1]), jit(col[2]))
    img = Image.new("RGBA", (W, H), paper_rgb + (255,))
    draw = ImageDraw.Draw(img)

    # TEXTURA do papel (lisa, pautada, quadriculada, fibras, manchas, margem).
    tex = pick_weighted(rng, {"liso": 8, "fibras": 2, "manchas": 1} if formal else cfg["paper_textures"])
    _DOC_META["paper_color"] = cname
    _DOC_META["paper_texture"] = tex
    _DOC_META["paper_formal"] = bool(formal)
    _apply_paper_texture(img, draw, tex, paper_rgb, rng)

    # MARCA D'AGUA ao fundo (desenhada antes do conteudo -> fica atras).
    if fp is not None and rng.random() < cfg.get("watermark_prob", 0):
        draw_watermark(img, rng, fp, W, H)

    return img, draw, (W, H)


def _apply_paper_texture(img, draw, tex, paper_rgb, rng):
    """Desenha a textura escolhida sobre o papel."""
    W, H = img.size
    line_c = tuple(clamp(c - 26, 165, 245) for c in paper_rgb)
    if tex == "pautado":
        step = rng.randint(34, 48)
        for y in range(int(H * 0.10), H, step):
            draw.line([(int(W * 0.05), y), (int(W * 0.95), y)], fill=line_c, width=1)
    elif tex == "quadriculado":
        step = rng.randint(26, 40)
        for y in range(0, H, step):
            draw.line([(0, y), (W, y)], fill=line_c, width=1)
        for x in range(0, W, step):
            draw.line([(x, 0), (x, H)], fill=line_c, width=1)
    elif tex == "margem":
        mxl = int(W * rng.uniform(0.08, 0.12))
        draw.line([(mxl, 0), (mxl, H)], fill=(205, 120, 120), width=2)
        for hy in np.linspace(H * 0.14, H * 0.86, 3):
            draw.ellipse([int(W * 0.025), int(hy) - 9, int(W * 0.025) + 18, int(hy) + 9],
                         fill=tuple(clamp(c - 18, 200, 245) for c in paper_rgb))
    elif tex == "fibras":
        arr = np.asarray(img.convert("RGB"), dtype=np.float32)
        rs = np.random.RandomState(rng.randint(0, 2 ** 31 - 1))
        noise = rs.normal(0, 6.5, arr.shape[:2])[..., None]
        img.paste(Image.fromarray(np.clip(arr + noise, 0, 255).astype(np.uint8), "RGB"), (0, 0))
    elif tex == "manchas":
        overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        od = ImageDraw.Draw(overlay)
        for _ in range(rng.randint(2, 5)):
            r = rng.randint(int(W * 0.04), int(W * 0.13))
            cx2 = rng.randint(0, W); cy2 = rng.randint(0, H)
            tone = rng.choice([(150, 130, 90), (120, 120, 110), (165, 140, 100)])
            od.ellipse([cx2 - r, cy2 - r, cx2 + r, cy2 + r], fill=tone + (rng.randint(10, 26),))
        overlay = overlay.filter(ImageFilter.GaussianBlur(W * 0.02))
        img.alpha_composite(overlay)
    elif tex == "pontilhado":
        step = rng.randint(28, 42)
        for y in range(step, H, step):
            for x in range(step, W, step):
                draw.point((x, y), fill=line_c); draw.point((x + 1, y), fill=line_c)
    elif tex == "milimetrado":
        light = tuple(clamp(c - 12, 205, 250) for c in paper_rgb)
        bold = tuple(clamp(c - 32, 155, 240) for c in paper_rgb)
        s = rng.randint(12, 18)
        for i, yy in enumerate(range(0, H, s)):
            draw.line([(0, yy), (W, yy)], fill=(bold if i % 5 == 0 else light), width=1)
        for i, xx in enumerate(range(0, W, s)):
            draw.line([(xx, 0), (xx, H)], fill=(bold if i % 5 == 0 else light), width=1)
    elif tex == "vinco":
        crease = tuple(clamp(c - 22, 175, 245) for c in paper_rgb)
        if rng.random() < 0.5:
            yy = rng.randint(int(H * 0.3), int(H * 0.7))
            draw.line([(0, yy + rng.randint(-3, 3)), (W, yy + rng.randint(-3, 3))], fill=crease, width=2)
        else:
            xx = rng.randint(int(W * 0.3), int(W * 0.7))
            draw.line([(xx + rng.randint(-3, 3), 0), (xx + rng.randint(-3, 3), H)], fill=crease, width=2)
    elif tex == "notebook":                            # caderno: pautado + margem + furos
        for yy in range(int(H * 0.10), H, rng.randint(36, 46)):
            draw.line([(int(W * 0.12), yy), (W, yy)], fill=line_c, width=1)
        draw.line([(int(W * 0.10), 0), (int(W * 0.10), H)], fill=(210, 130, 130), width=2)
        for hy in np.linspace(H * 0.12, H * 0.88, rng.choice([3, 4])):
            draw.ellipse([int(W * 0.03) - 9, int(hy) - 9, int(W * 0.03) + 9, int(hy) + 9],
                         fill=tuple(clamp(c - 16, 205, 248) for c in paper_rgb))
    elif tex == "parchment":                           # pergaminho: manchado/envelhecido suave
        arr = np.asarray(img.convert("RGB"), dtype=np.float32)
        rs = np.random.RandomState(rng.randint(0, 2 ** 31 - 1))
        small = rs.rand(max(8, H // 30), max(8, W // 30)).astype(np.float32)
        bl = np.asarray(Image.fromarray((small * 255).astype(np.uint8)).resize((W, H), BICUBIC)
                        .filter(ImageFilter.GaussianBlur(W / 110)), dtype=np.float32) / 255.0
        arr *= (0.90 + 0.10 * bl)[..., None]
        img.paste(Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB"), (0, 0))


# ===========================================================================
#  APARENCIA PROFISSIONAL: tema, logo, timbre, rodape, carimbo
# ===========================================================================
ACCENT_COLORS = [
    (31, 78, 121), (15, 76, 58), (122, 32, 42), (63, 42, 112),
    (22, 62, 92), (150, 95, 22), (38, 38, 44), (0, 90, 110), (90, 30, 90),
]

# Marcas FAKE (nomes inventados a partir de silabas; nao sao empresas reais).
BRAND_PREFIX = ["Nov", "Tecno", "Inova", "Globo", "Prime", "Verde", "Solu", "Maxi", "Alfa",
                "Nexa", "Lumi", "Eco", "Orbi", "Zeta", "Brava", "Cordi", "Vexa", "Quanta",
                "Estra", "Aurea", "Delta", "Sigma", "Vitta", "Forte", "Clara", "Onda",
                "Pleno", "Uni", "Mega", "Hexa", "Astra", "Belo", "Terra", "Vivo"]
BRAND_CORE = ["corp", "tech", "lab", "soft", "log", "serv", "nova", "sys", "plus", "ware",
              "max", "line", "flow", "gen", "mix", "pro", "data", "care", "fy", "ix", "tek"]
BRAND_LEGAL = ["Ltda", "S.A.", "ME", "Group", "Co.", "& Cia", "Solucoes", "Sistemas",
               "Consultoria", "Servicos", "Industria", "Holding"]


def fake_brand(rng):
    """Nome de marca FAKE (inventado, sem relacao com empresa real)."""
    base = rng.choice(BRAND_PREFIX) + rng.choice(BRAND_CORE)
    base = base[0].upper() + base[1:]
    if rng.random() < 0.55:
        base += " " + rng.choice(BRAND_LEGAL)
    return base


def lerp(a, b, t):
    return a + (b - a) * t


def sample_fullness(rng, cfg):
    """Quao 'cheio' o documento fica (0=vazio .. 1=lotado)."""
    w = cfg.get("density_weights", {"vazio": 1, "medio": 2, "cheio": 2, "lotado": 1})
    bucket = pick_weighted(rng, w)
    base = {"vazio": 0.16, "medio": 0.5, "cheio": 0.8, "lotado": 1.0}[bucket]
    val = clamp(base + rng.uniform(-0.08, 0.08), 0.05, 1.0)
    _DOC_META["density"] = bucket
    _DOC_META["fullness"] = round(val, 2)
    return val


def make_theme(rng):
    return {"accent": rng.choice(ACCENT_COLORS),
            "header": pick_weighted(rng, {"bar": 2, "badge": 2, "minimal": 1})}


def _company_initials(company, cjk):
    company = (company or "").strip()
    if not company:
        return "AB"
    if cjk:
        return company[:2]
    words = [w for w in re.split(r"[\s\.\-,]+", company) if w]
    ini = "".join(w[0] for w in words[:2]).upper()
    return ini or company[:2].upper()


def make_logo(rng, color, size, initials, font, ini_color=(255, 255, 255)):
    """Gera um 'logo' geometrico simples com iniciais."""
    s = int(size)
    logo = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(logo)
    shape = rng.choice(["circle", "square", "rings", "triangle", "hex", "shield"])
    if shape == "circle":
        d.ellipse([1, 1, s - 1, s - 1], fill=color)
    elif shape == "square":
        d.rounded_rectangle([1, 1, s - 1, s - 1], radius=int(s * 0.18), fill=color)
    elif shape == "rings":
        d.ellipse([1, 1, s - 1, s - 1], outline=color, width=max(2, int(s * 0.12)))
        d.ellipse([s * 0.30, s * 0.30, s * 0.70, s * 0.70], fill=color)
    elif shape == "triangle":
        d.polygon([(s / 2, 2), (s - 2, s - 2), (2, s - 2)], fill=color)
    elif shape == "shield":
        d.polygon([(s * 0.5, 2), (s - 2, s * 0.25), (s - 2, s * 0.6),
                   (s * 0.5, s - 2), (2, s * 0.6), (2, s * 0.25)], fill=color)
    else:  # hex
        pts = [(s / 2 + s / 2 * 0.95 * math.cos(math.radians(60 * k - 30)),
                s / 2 + s / 2 * 0.95 * math.sin(math.radians(60 * k - 30))) for k in range(6)]
        d.polygon(pts, fill=color)
    try:
        bb = d.textbbox((0, 0), initials, font=font)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        d.text(((s - tw) / 2 - bb[0], (s - th) / 2 - bb[1]), initials, font=font, fill=ini_color)
    except Exception:
        pass
    return logo


def draw_letterhead(img, draw, cfg, rng, fk, loc, fp, W, H, mx, theme, cjk):
    """Cabecalho profissional (timbre + logo). Retorna o y inicial do corpo."""
    accent = theme["accent"]
    company = fake_brand(rng) if rng.random() < 0.6 else (fk.company() if hasattr(fk, "company") else fk.name())
    initials = _company_initials(company, cjk)
    contact = fk.address().replace("\n", " ") if hasattr(fk, "address") else ""
    style = theme["header"]
    top = int(H * 0.032)
    lcat = "cjk" if cjk else "sans"

    if style == "bar":
        bar_h = int(H * 0.072)
        draw.rectangle([0, 0, W, bar_h], fill=accent)
        ls = int(bar_h * 0.66)
        lf = fp.pick(rng, lcat, ls * 0.42, cjk=cjk)
        logo = make_logo(rng, (255, 255, 255), ls, initials, lf, ini_color=accent)
        img.paste(logo, (mx, (bar_h - ls) // 2), logo)
        cf = fp.pick(rng, "sans", H * 0.027, cjk=cjk)
        draw.text((mx + ls + 18, (bar_h - text_h(draw, company, cf)) / 2 - 2),
                  company, font=cf, fill=(255, 255, 255))
        y = bar_h + int(H * 0.022)
    elif style == "badge":
        ls = int(H * 0.072)
        lf = fp.pick(rng, lcat, ls * 0.42, cjk=cjk)
        logo = make_logo(rng, accent, ls, initials, lf)
        img.paste(logo, (mx, top), logo)
        cf = fp.pick(rng, "serif", H * 0.026, cjk=cjk)
        draw.text((mx + ls + 18, top + 2), company, font=cf, fill=accent)
        sf = fp.pick(rng, "sans", H * 0.0125, cjk=cjk)
        draw.text((mx + ls + 18, top + text_h(draw, company, cf) + 10),
                  contact[:70], font=sf, fill=(95, 95, 100))
        y = top + ls + int(H * 0.012)
        draw.line([(mx, y), (W - mx, y)], fill=accent, width=3)
        y += int(H * 0.02)
    else:  # minimal
        cf = fp.pick(rng, "serif", H * 0.03, cjk=cjk)
        tw = text_w(draw, company, cf)
        draw.text(((W - tw) / 2, top), company, font=cf, fill=accent)
        y = top + text_h(draw, company, cf) + int(H * 0.008)
        sf = fp.pick(rng, "sans", H * 0.012, cjk=cjk)
        cw2 = text_w(draw, contact[:70], sf)
        draw.text(((W - cw2) / 2, y), contact[:70], font=sf, fill=(110, 110, 115))
        y += text_h(draw, "Ag", sf) + int(H * 0.006)
        draw.line([(mx, y), (W - mx, y)], fill=accent, width=2)
        y += int(H * 0.02)
    return int(y)


def draw_footer(img, draw, cfg, rng, fk, loc, fp, W, H, mx, theme, cjk):
    accent = theme["accent"]
    y = int(H * 0.952)
    draw.line([(mx, y), (W - mx, y)], fill=accent, width=2)
    sf = fp.pick(rng, "sans", H * 0.0108, cjk=cjk)
    gray = (95, 95, 100)
    left = "Doc. %d/%05d" % (rng.randint(2016, 2025), rng.randint(1, 99999))
    mid = fk.phone_number() if hasattr(fk, "phone_number") else ""
    right = "Pag. 1/1"
    draw.text((mx, y + 6), left, font=sf, fill=gray)
    mw = text_w(draw, mid, sf); draw.text(((W - mw) / 2, y + 6), mid, font=sf, fill=gray)
    rw = text_w(draw, right, sf); draw.text((W - mx - rw, y + 6), right, font=sf, fill=gray)


def draw_stamp(img, rng, fp, W, H):
    """Carimbo/selo redondo. DISTRATOR: nao e assinatura, nao entra nas boxes."""
    s = int(min(W, H) * rng.uniform(0.10, 0.17))
    stamp = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(stamp)
    base = rng.choice([(170, 30, 30), (30, 45, 150), (35, 110, 60)])
    col = base + (rng.randint(120, 190),)
    lw = max(2, int(s * 0.04))
    d.ellipse([lw, lw, s - lw, s - lw], outline=col, width=lw)
    d.ellipse([s * 0.14, s * 0.14, s * 0.86, s * 0.86], outline=col, width=max(1, lw // 2))
    if fp.sans:
        f1 = fp.get(fp.sans[0], max(8, s * 0.13))
        try:
            txt = rng.choice(["VALIDADO", "REGISTRADO", "RECEBIDO", "CONFERIDO", "APROVADO"])
            num = "N %d" % rng.randint(1000, 9999)
            for t, fy in [(num, 0.30), (txt, 0.46)]:
                bb = d.textbbox((0, 0), t, font=f1)
                d.text(((s - (bb[2] - bb[0])) / 2 - bb[0], s * fy), t, font=f1, fill=col)
        except Exception:
            pass
    stamp = stamp.rotate(rng.uniform(-25, 25), expand=True, resample=BICUBIC)
    px = rng.randint(int(W * 0.55), int(W * 0.80))
    py = rng.randint(int(H * 0.58), int(H * 0.84))
    img.paste(stamp, (px, py), stamp)


def draw_brand_mark(img, draw, rng, fp, W, H, cjk):
    """Coloca uma LOGO/MARCA FAKE (logo geometrico + nome inventado) num canto."""
    brand = fake_brand(rng)
    ini = _company_initials(brand, cjk)
    accent = rng.choice(ACCENT_COLORS)
    ls = int(H * rng.uniform(0.026, 0.040))
    lf = fp.pick(rng, "sans", ls * 0.5)
    logo = make_logo(rng, accent, ls, ini, lf)
    nf = fp.pick(rng, "sans", ls * 0.52)
    nw = text_w(draw, brand, nf)
    block_w = ls + 8 + nw
    pad = int(W * 0.02)
    pos = rng.choice(["br", "bl"])        # so cantos de baixo (nao colide com timbre/logos do topo)
    if pos == "tr":
        x = W - pad - block_w; y = int(H * 0.012)
    elif pos == "bl":
        x = pad; y = H - pad - ls
    else:
        x = W - pad - block_w; y = H - pad - ls
    x = max(pad, x)
    img.paste(logo, (int(x), int(y)), logo)
    draw.text((x + ls + 8, y + (ls - text_h(draw, brand, nf)) / 2 - 1), brand, font=nf, fill=accent)


def draw_watermark(img, rng, fp, W, H, brand=None):
    """Marca d'agua faint ao fundo: texto diagonal, texto repetido (tiled) ou logo grande."""
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    style = rng.choice(["diagonal", "tiled", "biglogo"])
    g = rng.randint(105, 165)
    if style == "biglogo":
        s = int(min(W, H) * rng.uniform(0.45, 0.62))
        a = rng.randint(18, 32)
        ini = (brand or fake_brand(rng))[:2].upper()
        f = fp.pick(rng, "sans", s * 0.4)
        logo = make_logo(rng, (g, g, g, a), s, ini, f, ini_color=(g, g, g, a))
        layer.paste(logo, ((W - s) // 2, (H - s) // 2), logo)
    else:
        txt = brand or rng.choice(["CONFIDENCIAL", "ORIGINAL", "COPIA", "RASCUNHO",
                                   "VIA UNICA", "CONTROLADO", "DOCUMENTO", "INTERNO",
                                   fake_brand(rng)])
        if style == "diagonal":
            fsz = int(W * rng.uniform(0.09, 0.14)); a = rng.randint(32, 54)
        else:
            fsz = int(W * rng.uniform(0.035, 0.055)); a = rng.randint(22, 40)
        f = fp.pick(rng, "sans", fsz)
        strip = render_text_strip(txt, f, (g, g, g))
        strip.putalpha(strip.split()[3].point(lambda v: int(v * a / 255)))
        strip = strip.rotate(rng.uniform(22, 38), expand=True, resample=BICUBIC)
        sw, sh = strip.size
        if style == "diagonal":
            layer.paste(strip, ((W - sw) // 2, (H - sh) // 2), strip)
        else:  # tiled
            stepx = max(1, int(sw * 1.3)); stepy = max(1, int(sh * 2.0))
            row = 0
            for yy in range(0, H, stepy):
                xoff = (row % 2) * (stepx // 2)
                for xx in range(-stepx, W, stepx):
                    layer.paste(strip, (xx + xoff, yy), strip)
                row += 1
    img.alpha_composite(layer)


def add_decorations(img, draw, cfg, rng, fk, loc, fp, W, H, mx, theme, cjk,
                    footer=True, stamp=True, brand=True, boxes=()):
    if footer and rng.random() < cfg.get("footer_prob", 0):
        draw_footer(img, draw, cfg, rng, fk, loc, fp, W, H, mx, theme, cjk)
    if stamp and rng.random() < cfg.get("stamp_prob", 0):
        draw_stamp(img, rng, fp, W, H)
    if brand and rng.random() < cfg.get("brand_mark_prob", 0):
        draw_brand_mark(img, draw, rng, fp, W, H, cjk)
    if rng.random() < cfg.get("scratch_prob", 0):
        draw_scratches(img, draw, rng, W, H, boxes)
    if rng.random() < cfg.get("defect_prob", 0):
        draw_defects(img, draw, rng, W, H)


# ===========================================================================
#  TEXTURA AMASSADA E EFEITOS DE DIGITALIZACAO (SCAN)
# ===========================================================================
def apply_crumple(img, rng, strength):
    """Sombreamento procedural de papel amassado + algumas dobras."""
    W, H = img.size
    rs = np.random.RandomState(rng.randint(0, 2 ** 31 - 1))
    sw, sh = max(8, W // 38), max(8, H // 38)
    noise = rs.rand(sh, sw).astype(np.float32)
    nimg = Image.fromarray((noise * 255).astype(np.uint8)).resize((W, H), BICUBIC)
    nimg = nimg.filter(ImageFilter.GaussianBlur(max(1, W / 260)))
    n = np.asarray(nimg, dtype=np.float32) / 255.0
    gy, gx = np.gradient(n)
    shade = np.clip(1.0 + strength * 6.0 * (gx + gy), 1 - strength, 1 + strength)
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) * shade[..., None]
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    d = ImageDraw.Draw(out, "RGBA")
    for _ in range(rng.randint(0, 3)):
        a = rng.randint(8, 22)
        if rng.random() < 0.5:
            x = rng.randint(0, W)
            d.line([(x, 0), (x + rng.randint(-40, 40), H)], fill=(0, 0, 0, a), width=rng.randint(1, 2))
        else:
            yln = rng.randint(0, H)
            d.line([(0, yln), (W, yln + rng.randint(-40, 40))], fill=(0, 0, 0, a), width=rng.randint(1, 2))
    return out


def apply_vignette(img, rng):
    W, H = img.size
    mask = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask).ellipse([int(W * 0.04), int(H * 0.04), int(W * 0.96), int(H * 0.96)], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(W * 0.10))
    m = np.asarray(mask, dtype=np.float32) / 255.0
    strength = rng.uniform(0.10, 0.26)
    factor = (1 - strength) + strength * m
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) * factor[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")


def apply_edge(img, rng):
    W, H = img.size
    d = ImageDraw.Draw(img)
    g = rng.randint(15, 65)
    col = (g, g, g, 255)
    for s in rng.sample(["t", "b", "l", "r"], rng.randint(1, 2)):
        wpx = rng.randint(int(min(W, H) * 0.008), int(min(W, H) * 0.03))
        if s == "t": d.rectangle([0, 0, W, wpx], fill=col)
        elif s == "b": d.rectangle([0, H - wpx, W, H], fill=col)
        elif s == "l": d.rectangle([0, 0, wpx, H], fill=col)
        else: d.rectangle([W - wpx, 0, W, H], fill=col)
    return img


def _rotate_point(x, y, cx, cy, ang_deg):
    rad = math.radians(ang_deg)
    c, s = math.cos(rad), math.sin(rad)
    dx, dy = x - cx, y - cy
    return cx + c * dx + s * dy, cy - s * dx + c * dy


def rotate_box(box, ang, W, H):
    """Roda os 4 cantos da caixa (igual a pagina) e devolve a AABB resultante."""
    cx, cy = W / 2.0, H / 2.0
    pts = [(box[0], box[1]), (box[2], box[1]), (box[2], box[3]), (box[0], box[3])]
    rp = [_rotate_point(x, y, cx, cy, ang) for x, y in pts]
    xs = [p[0] for p in rp]; ys = [p[1] for p in rp]
    x0 = clamp(min(xs), 0, W); y0 = clamp(min(ys), 0, H)
    x1 = clamp(max(xs), 0, W); y1 = clamp(max(ys), 0, H)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    return (x0, y0, x1, y1)


def _homography(src, dst):
    """Matriz 3x3 (homografia) que leva os pontos src -> dst."""
    A = []
    for (x, y), (u, v) in zip(src, dst):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y, -u])
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y, -v])
    A = np.array(A, dtype=np.float64)
    _, _, Vt = np.linalg.svd(A)
    Hm = Vt[-1].reshape(3, 3)
    return Hm / Hm[2, 2]


def _apply_h(Hm, x, y):
    p = Hm @ np.array([x, y, 1.0])
    return p[0] / p[2], p[1] / p[2]


def apply_perspective(img, boxes, rng, paper, max_frac=0.06):
    """Distorcao de perspectiva (keystone) como foto de papel inclinado.
    Move os cantos formando um trapezio e puxa UMA ponta mais para dentro.
    Transforma as bounding boxes pela mesma homografia."""
    W, H = img.size
    src = [(0, 0), (W, 0), (W, H), (0, H)]
    a = W * rng.uniform(0.02, max_frac)
    b = H * rng.uniform(0.0, max_frac * 0.6)
    tl, tr, br, bl = ([float(x), float(y)] for x, y in src)
    mode = rng.choice(["top", "bottom", "left", "right"])
    if mode == "top":
        tl[0] += a; tr[0] -= a; tl[1] += b; tr[1] += b
    elif mode == "bottom":
        bl[0] += a; br[0] -= a; bl[1] -= b; br[1] -= b
    elif mode == "left":
        tl[1] += a; bl[1] -= a; tl[0] += b; bl[0] += b
    else:
        tr[1] += a; br[1] -= a; tr[0] -= b; br[0] -= b
    dst = [tl, tr, br, bl]
    # acentua UMA ponta puxando-a para dentro (em direcao ao centro)
    k = rng.randint(0, 3)
    cx, cy = W / 2.0, H / 2.0
    dst[k][0] += (cx - dst[k][0]) * rng.uniform(0.06, 0.20)
    dst[k][1] += (cy - dst[k][1]) * rng.uniform(0.06, 0.20)
    dst = [tuple(p) for p in dst]
    try:
        Hf = _homography(src, dst)                 # entrada -> saida
        if abs(np.linalg.det(Hf)) < 1e-8:          # homografia degenerada -> aborta
            return img, boxes
        Hi = np.linalg.inv(Hf); Hi = Hi / Hi[2, 2]  # saida -> entrada (p/ PIL)
        coeffs = [float(v) for v in Hi.flatten()[:8]]
        if not np.isfinite(coeffs).all():
            return img, boxes
        out = img.transform((W, H), Image.PERSPECTIVE, coeffs,
                            resample=BICUBIC, fillcolor=tuple(paper) + (255,))
    except Exception:
        return img, boxes
    nb = []
    for bx in boxes:
        pts = [(bx[0], bx[1]), (bx[2], bx[1]), (bx[2], bx[3]), (bx[0], bx[3])]
        tp = [_apply_h(Hf, x, y) for x, y in pts]
        xsv = [p[0] for p in tp]; ysv = [p[1] for p in tp]
        x0 = clamp(min(xsv), 0, W); y0 = clamp(min(ysv), 0, H)
        x1 = clamp(max(xsv), 0, W); y1 = clamp(max(ysv), 0, H)
        if x1 - x0 >= 3 and y1 - y0 >= 3:
            nb.append((x0, y0, x1, y1))
    return out, nb


def apply_motion_blur(img, rng):
    """Desfoque de movimento (foto tremida) numa direcao aleatoria, SEM wrap de borda."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    H, W = arr.shape[:2]
    k = rng.randint(5, 13)
    ang = rng.choice([0, 45, 90, 135])
    m = k // 2 + 1
    pad = np.pad(arr, ((m, m), (m, m), (0, 0)), mode="edge")   # replica borda (sem circular)
    acc = np.zeros_like(arr)
    for t in range(k):
        off = t - k // 2
        if ang == 0:
            dy, dx = 0, off
        elif ang == 90:
            dy, dx = off, 0
        elif ang == 45:
            dy, dx = off, -off
        else:
            dy, dx = off, off
        acc += pad[m + dy: m + dy + H, m + dx: m + dx + W]
    acc /= k
    return Image.fromarray(np.clip(acc, 0, 255).astype(np.uint8), "RGB").convert("RGBA")


def apply_lowquality(img, rng, scale_range):
    """Baixa qualidade: reduz e amplia (perde detalhe)."""
    W, H = img.size
    s = rng.uniform(scale_range[0], scale_range[1])
    sw, sh = max(1, int(W * s)), max(1, int(H * s))
    down = getattr(Image, "Resampling", Image).BILINEAR
    up = rng.choice([getattr(Image, "Resampling", Image).BILINEAR,
                     getattr(Image, "Resampling", Image).NEAREST])
    return img.resize((sw, sh), down).resize((W, H), up)


def apply_jpeg_artifacts(img, rng, q_range):
    """Re-codifica em JPEG de baixa qualidade -> artefatos de blocos."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=rng.randint(q_range[0], q_range[1]))
    buf.seek(0)
    return Image.open(buf).convert("RGBA")


def apply_yellowing(img, rng):
    """Papel amarelado/envelhecido: tom amarelo-marrom, mais forte nas bordas."""
    W, H = img.size
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    arr = arr * (np.array([1.0, 0.97, 0.86]) - rng.uniform(0.0, 0.05))
    yy = (((np.arange(H, dtype=np.float32) - H / 2.0) / (H / 2.0)) ** 2)[:, None]   # broadcast
    xx = (((np.arange(W, dtype=np.float32) - W / 2.0) / (W / 2.0)) ** 2)[None, :]
    d = np.sqrt(xx + yy)
    edge = np.clip((d - 0.6) / 0.8, 0, 1) * rng.uniform(0.12, 0.30)
    arr[..., 0] *= (1 - edge * 0.15)
    arr[..., 1] *= (1 - edge * 0.30)
    arr[..., 2] *= (1 - edge * 0.55)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")


def apply_stains(img, rng):
    """Manchas como se algo tivesse caido/derramado: aneis de cafe, gotas, respingos."""
    W, H = img.size
    overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    tone = rng.choice([(120, 80, 40), (95, 72, 50), (110, 95, 60), (70, 90, 72)])
    for _ in range(rng.randint(1, 3)):
        cx, cy = rng.randint(0, W), rng.randint(int(H * 0.1), H)
        r = rng.randint(int(min(W, H) * 0.04), int(min(W, H) * 0.13))
        kind = rng.choice(["ring", "blob", "splash"])
        if kind == "ring":
            d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=tone + (rng.randint(60, 110),), width=max(2, r // 8))
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=tone + (rng.randint(12, 28),))
        elif kind == "blob":
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=tone + (rng.randint(20, 45),))
        else:
            d.ellipse([cx - r // 2, cy - r // 2, cx + r // 2, cy + r // 2], fill=tone + (rng.randint(30, 60),))
            for _ in range(rng.randint(6, 16)):
                a = rng.uniform(0, 6.283); dist = rng.uniform(r * 0.6, r * 2.2)
                dx, dy = int(cx + dist * math.cos(a)), int(cy + dist * math.sin(a))
                rr = rng.randint(2, max(3, r // 6))
                d.ellipse([dx - rr, dy - rr, dx + rr, dy + rr], fill=tone + (rng.randint(30, 70),))
    overlay = overlay.filter(ImageFilter.GaussianBlur(rng.uniform(0.6, 1.6)))
    base = img.convert("RGBA")
    base.alpha_composite(overlay)
    return base


def apply_torn_edge(img, rng, paper):
    """Papel rasgado: uma das bordas fica recortada/irregular."""
    base = img.convert("RGBA")
    W, H = base.size
    d = ImageDraw.Draw(base)
    side = rng.choice(["t", "b", "l", "r"])
    depth = rng.randint(int(min(W, H) * 0.02), int(min(W, H) * 0.06))
    bg = tuple(int(c * 0.95) for c in paper[:3]) + (255,)      # "area faltando" ~ cor do papel
    fringe = tuple(int(c * 0.66) for c in paper[:3]) + (255,)   # franja escura do rasgo
    if side in ("t", "b"):
        step = max(8, W // 40)
        xs = list(range(0, W + step, step))
        offs = [rng.randint(0, depth) for _ in xs]
        if side == "t":
            jag = [(x, o) for x, o in zip(xs, offs)]; poly = [(0, 0)] + jag + [(W, 0)]
        else:
            jag = [(x, H - 1 - o) for x, o in zip(xs, offs)]; poly = [(0, H)] + jag + [(W, H)]
    else:
        step = max(8, H // 40)
        ys = list(range(0, H + step, step))
        offs = [rng.randint(0, depth) for _ in ys]
        if side == "l":
            jag = [(o, y) for o, y in zip(offs, ys)]; poly = [(0, 0)] + jag + [(0, H)]
        else:
            jag = [(W - 1 - o, y) for o, y in zip(offs, ys)]; poly = [(W, 0)] + jag + [(W, H)]
    d.polygon(poly, fill=bg)
    d.line(jag, fill=fringe, width=2)
    return base


def apply_gloss(img, rng):
    """Papel brilhoso: faixa de brilho especular (reflexo de luz)."""
    W, H = img.size
    glow = Image.new("L", (W, H), 0)
    gd = ImageDraw.Draw(glow)
    bw = int(W * rng.uniform(0.18, 0.32))
    x0 = rng.randint(int(-W * 0.1), int(W * 0.6))
    gd.polygon([(x0, 0), (x0 + bw, 0), (x0 + bw - int(W * 0.3), H), (x0 - int(W * 0.3), H)], fill=255)
    glow = glow.filter(ImageFilter.GaussianBlur(W * 0.06))
    g = np.asarray(glow, dtype=np.float32) / 255.0 * rng.uniform(0.12, 0.26)
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    arr = arr + (255 - arr) * g[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")


def apply_matte(img, rng):
    """Papel fosco: leve perda de contraste + granulado fino, sem brilho."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    mean = arr.mean()
    arr = mean + (arr - mean) * rng.uniform(0.88, 0.96)
    rs = np.random.RandomState(rng.randint(0, 2 ** 31 - 1))
    arr += rs.normal(0, rng.uniform(2.0, 4.0), (arr.shape[0], arr.shape[1], 1))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")


def draw_scratches(img, draw, rng, W, H, boxes=()):
    """Riscos/rabiscos de caneta sobre os DADOS (rasuras, tracos cancelando texto).
    Concentrados na area de dados; NUNCA por cima de uma assinatura (recebe as boxes)."""
    pen = rng.choice([(20, 30, 120), (15, 15, 18), (150, 25, 25)])
    for _ in range(rng.randint(1, 4)):
        y = rng.randint(int(H * 0.12), int(H * 0.72))
        x0 = rng.randint(int(W * 0.07), int(W * 0.40))
        x1 = min(int(W * 0.62), x0 + rng.randint(int(W * 0.10), int(W * 0.30)))
        seg = (x0 - 4, y - 14, x1 + 4, y + 14)
        if any(not (seg[2] < b[0] or seg[0] > b[2] or seg[3] < b[1] or seg[1] > b[3]) for b in boxes):
            continue                                # interseccao com assinatura -> pula
        kind = rng.choices(["strike", "scribble", "whiteout", "xmark"], weights=[4, 2, 1, 1])[0]
        if kind == "strike":                        # traco cancelando (ondulado)
            wob = rng.randint(2, 5)
            pts = [(x0 + (x1 - x0) * s / 8.0, y + rng.randint(-wob, wob)) for s in range(9)]
            draw.line(pts, fill=pen, width=rng.randint(2, 4))
        elif kind == "scribble":                    # rabisco zigue-zague (rasura)
            w = rng.randint(int(W * 0.05), int(W * 0.14)); h = rng.randint(8, 22)
            pts = [(x0 + s, y + (h if (s // 6) % 2 else -h) // 2 + rng.randint(-2, 2)) for s in range(0, w, 6)]
            draw.line(pts, fill=pen, width=rng.randint(2, 4))
        elif kind == "whiteout":                    # corretivo (fita branca por cima)
            wy = y - rng.randint(4, 10)
            draw.rectangle([x0, wy, x1, wy + rng.randint(12, 20)], fill=(252, 250, 245))
        else:                                       # "X" cancelando um campo
            draw.line([(x0, y - 12), (x1, y + 12)], fill=pen, width=rng.randint(2, 4))
            draw.line([(x0, y + 12), (x1, y - 12)], fill=pen, width=rng.randint(2, 4))


def apply_brightness_contrast(img, rng):
    """Jitter de BRILHO e CONTRASTE (varia a exposicao do scan/foto)."""
    im = img.convert("RGB")
    im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.82, 1.18))
    im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.78, 1.28))
    return im.convert("RGBA")


def apply_lightburst(img, rng):
    """ESTOURO DE LUZ / superexposicao: empurra os tons para o branco (global ou local)."""
    W, H = img.size
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    if rng.random() < 0.45:
        arr = arr + (255 - arr) * rng.uniform(0.12, 0.30)                 # global
    else:
        mask = Image.new("L", (W, H), 0)
        cx, cy = rng.randint(0, W), rng.randint(0, H)
        r = int(min(W, H) * rng.uniform(0.22, 0.5))
        ImageDraw.Draw(mask).ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
        m = np.asarray(mask.filter(ImageFilter.GaussianBlur(r * 0.55)), dtype=np.float32)[..., None] / 255.0
        arr = arr + (255 - arr) * m * rng.uniform(0.5, 0.9)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")


def apply_fold(img, rng):
    """Papel DOBRADO: 1-2 vincos retos com sombra (banda escurecida no vinco)."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    H, W = arr.shape[:2]
    for _ in range(rng.randint(1, 2)):
        depth = rng.uniform(0.10, 0.20); w = rng.randint(5, 9)
        if rng.random() < 0.5:
            pos = rng.randint(int(H * 0.18), int(H * 0.82)); a, b = max(0, pos - w), min(H, pos + w)
            g = np.abs(np.linspace(-1, 1, b - a))[:, None, None]
            arr[a:b] *= (1 - depth * (1 - g))
        else:
            pos = rng.randint(int(W * 0.18), int(W * 0.82)); a, b = max(0, pos - w), min(W, pos + w)
            g = np.abs(np.linspace(-1, 1, b - a))[None, :, None]
            arr[:, a:b] *= (1 - depth * (1 - g))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")


def draw_defects(img, draw, rng, W, H):
    """Defeitos fisicos: furos de fichario, marca de grampo, borrao de tinta, poeira."""
    kind = rng.choices(["holes", "staple", "blot", "dust"], weights=[3, 2, 3, 2])[0]
    if kind == "holes":
        x = int(W * rng.uniform(0.02, 0.05))
        for hy in np.linspace(H * 0.2, H * 0.8, rng.choice([2, 3])):
            r = int(min(W, H) * 0.012)
            draw.ellipse([x - r, int(hy) - r, x + r, int(hy) + r], fill=(246, 246, 247), outline=(178, 178, 182))
    elif kind == "staple":
        x = int(W * rng.uniform(0.05, 0.12)); y = int(H * rng.uniform(0.04, 0.09))
        L = int(min(W, H) * 0.026)
        draw.line([(x, y), (x + L, y + rng.randint(-4, 4))], fill=(120, 120, 126), width=2)
        draw.ellipse([x - 2, y - 2, x + 2, y + 2], fill=(90, 90, 96))
        draw.ellipse([x + L - 2, y - 2, x + L + 2, y + 2], fill=(90, 90, 96))
    elif kind == "blot":
        col = rng.choice([(20, 30, 120), (15, 15, 18), (120, 20, 24)])
        cx, cy = rng.randint(int(W * 0.1), int(W * 0.9)), rng.randint(int(H * 0.1), int(H * 0.85))
        r = rng.randint(4, 12)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)
        for _ in range(rng.randint(3, 9)):
            a = rng.uniform(0, 6.283); dist = rng.uniform(r, r * 3); rr = rng.randint(1, 3)
            dx, dy = int(cx + dist * math.cos(a)), int(cy + dist * math.sin(a))
            draw.ellipse([dx - rr, dy - rr, dx + rr, dy + rr], fill=col)
    else:
        for _ in range(rng.randint(25, 70)):
            draw.point((rng.randint(0, W), rng.randint(0, H)), fill=rng.choice([(60, 60, 60), (205, 205, 205)]))


def apply_color_cast(img, rng):
    """Dominante de cor (scanner/foto): quente, frio, esverdeado, amarelado, magenta."""
    cast = rng.choice([(1.06, 1.0, 0.93), (0.94, 0.99, 1.08), (0.97, 1.05, 0.95),
                       (1.06, 1.02, 0.9), (1.0, 0.95, 1.05)])
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) * np.array(cast)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")


def apply_saturation(img, rng):
    return ImageEnhance.Color(img.convert("RGB")).enhance(rng.uniform(0.5, 1.4)).convert("RGBA")


def apply_sepia(img, rng):
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    out = np.stack([0.393 * r + 0.769 * g + 0.189 * b,
                    0.349 * r + 0.686 * g + 0.168 * b,
                    0.272 * r + 0.534 * g + 0.131 * b], axis=-1)
    k = rng.uniform(0.6, 1.0)
    out = arr * (1 - k) + out * k
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB").convert("RGBA")


def apply_photocopy(img, rng):
    """Fotocopia: alto contraste + clareamento + estrias verticais de toner."""
    im = ImageEnhance.Contrast(img.convert("RGB")).enhance(rng.uniform(1.4, 1.9))
    im = ImageEnhance.Brightness(im).enhance(rng.uniform(1.02, 1.12))
    arr = np.asarray(im, dtype=np.float32)
    for _ in range(rng.randint(0, 4)):
        x = rng.randint(0, arr.shape[1] - 2); w = rng.randint(1, 3)
        arr[:, x:x + w] *= rng.uniform(0.78, 0.95)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")


def apply_chromatic_aberration(img, rng):
    """Aberracao cromatica: desloca os canais R/B alguns pixels (franja de lente)."""
    r, g, b = img.convert("RGB").split()
    s = rng.randint(1, 3)
    r = ImageChops.offset(r, rng.randint(-s, s), rng.randint(-s, s))
    b = ImageChops.offset(b, rng.randint(-s, s), rng.randint(-s, s))
    return Image.merge("RGB", (r, g, b)).convert("RGBA")


def apply_banding(img, rng):
    """Bandas/estrias de fotocopiadora (horizontais ou verticais)."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    H, W = arr.shape[:2]
    period = rng.randint(6, 22); amp = rng.uniform(0.03, 0.09)
    if rng.random() < 0.5:
        band = (1 + amp * np.sin(np.arange(H) * 2 * np.pi / period))[:, None, None]
    else:
        band = (1 + amp * np.sin(np.arange(W) * 2 * np.pi / period))[None, :, None]
    arr *= band
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")


def apply_speckle(img, rng):
    """Ruido sal-e-pimenta esparso."""
    arr = np.asarray(img.convert("RGB")).copy()
    rs = np.random.RandomState(rng.randint(0, 2 ** 31 - 1))
    n = rs.rand(arr.shape[0], arr.shape[1])
    arr[n < rng.uniform(0.002, 0.010)] = 0
    arr[n > 1 - rng.uniform(0.002, 0.010)] = 255
    return Image.fromarray(arr, "RGB").convert("RGBA")


def finalize_page(img, boxes, cfg, rng):
    """Amassado + amarelado + manchas + DOBRA + inclinacao + PERSPECTIVA (com transform das
    boxes) + rasgo + vinheta + borda + cinza + cor/sepia/fotocopia + luz + BAIXA QUALIDADE."""
    W, H = img.size
    # Cor de fundo p/ preencher os cantos no skew: pega o ponto MAIS CLARO entre
    # varios candidatos (evita pegar a barra colorida do timbre no topo).
    try:
        pts = [(3, H - 3), (W - 3, H - 3), (W // 2, H - 3), (3, H // 2), (W - 3, H // 2),
               (3, 3), (W - 3, 3)]
        cands = [img.getpixel(p)[:3] for p in pts]
        paper = max(cands, key=lambda c: sum(c))
    except Exception:
        paper = (250, 250, 248)
    sc = cfg.get("scan", {})
    eff = []

    def fx(name, prob):                              # aplica c/ prob. e REGISTRA o efeito
        if rng.random() < prob:
            eff.append(name); return True
        return False

    if fx("amassado", cfg.get("crumple_prob", 0)):
        lo, hi = cfg.get("crumple_strength", [0.10, 0.22])
        img = apply_crumple(img, rng, rng.uniform(lo, hi))
    if fx("amarelado", cfg.get("yellowing_prob", 0)):
        img = apply_yellowing(img, rng)
    if fx("manchas", cfg.get("stain_prob", 0)):
        img = apply_stains(img, rng)
    if fx("dobra", cfg.get("fold_prob", 0)):
        img = apply_fold(img, rng)

    # --- Geometria: inclinacao (skew) e perspectiva (foto inclinada) ---
    if fx("skew", sc.get("skew_prob", 0)):
        m = sc.get("skew_max_deg", 2.5)
        ang = rng.uniform(-m, m)
        img = img.rotate(ang, resample=BICUBIC, fillcolor=tuple(paper) + (255,))
        boxes = [b for b in (rotate_box(bb, ang, W, H) for bb in boxes) if b]
    if fx("perspectiva", sc.get("perspective_prob", 0)):
        img, boxes = apply_perspective(img, boxes, rng, paper, sc.get("perspective_max", 0.06))
    if fx("rasgado", cfg.get("torn_prob", 0)):
        img = apply_torn_edge(img, rng, paper)

    # --- Iluminacao / cor / acabamento ---
    if fx("vinheta", sc.get("shadow_prob", 0)):
        img = apply_vignette(img, rng)
    if fx("borda_scanner", sc.get("edge_prob", 0)):
        img = apply_edge(img, rng)
    if fx("cinza", sc.get("grayscale_prob", 0)):
        img = ImageOps.grayscale(img).convert("RGB").convert("RGBA")
    else:                                            # cor/sepia so se NAO virou cinza
        if fx("dominante_cor", cfg.get("color_cast_prob", 0)):
            img = apply_color_cast(img, rng)
        if fx("saturacao", cfg.get("saturation_prob", 0)):
            img = apply_saturation(img, rng)
        if fx("sepia", cfg.get("sepia_prob", 0)):
            img = apply_sepia(img, rng)
    if fx("fotocopia", cfg.get("photocopy_prob", 0)):
        img = apply_photocopy(img, rng)
    if fx("acabamento", cfg.get("finish_prob", 0)):  # acabamento: brilhoso OU fosco
        if rng.random() < 0.5:
            img = apply_gloss(img, rng); eff[-1] = "brilhoso"
        else:
            img = apply_matte(img, rng); eff[-1] = "fosco"
    if fx("estouro_luz", cfg.get("lightburst_prob", 0)):
        img = apply_lightburst(img, rng)
    if fx("brilho_contraste", cfg.get("bc_prob", 0)):
        img = apply_brightness_contrast(img, rng)

    # --- Baixa qualidade: movimento, downscale/upscale, JPEG, ruido, desfoque ---
    if fx("desfoque_movimento", sc.get("motion_blur_prob", 0)):
        img = apply_motion_blur(img, rng)
    if fx("baixa_qualidade", sc.get("lowquality_prob", 0)):
        img = apply_lowquality(img, rng, sc.get("lowquality_scale", [0.4, 0.75]))
    if fx("aberracao_cromatica", cfg.get("chroma_prob", 0)):
        img = apply_chromatic_aberration(img, rng)
    if fx("bandas", cfg.get("banding_prob", 0)):
        img = apply_banding(img, rng)
    if fx("sal_pimenta", cfg.get("speckle_prob", 0)):
        img = apply_speckle(img, rng)
    if cfg.get("paper_noise", 0) > 0:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32)
        rs = np.random.RandomState(rng.randint(0, 2 ** 31 - 1))   # ruido deterministico (vem do rng)
        arr += rs.normal(0, cfg["paper_noise"], (arr.shape[0], arr.shape[1], 1))   # 1 canal (3x menos custo)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
        eff.append("ruido")
    if fx("desfoque", sc.get("blur_prob", 0)):
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.9)))
    if fx("jpeg", sc.get("jpeg_prob", 0)):
        img = apply_jpeg_artifacts(img, rng, sc.get("jpeg_quality", [18, 45]))
    _DOC_META["effects"] = eff
    return img, boxes


# ===========================================================================
#  CARIMBAR ASSINATURA E CALCULAR BBOX
# ===========================================================================
def fit_into(sig, max_w, max_h, rng, cfg, allow_overflow=1.0):
    """Escala sig (RGBA) p/ caber em (max_w, max_h) preservando aspecto. O jitter de
    escala apenas REDUZ (nunca estoura o alvo, evitando vazar p/ a celula vizinha)."""
    sw, sh = sig.size
    if sw == 0 or sh == 0:
        return None
    fit = min(max_w / sw, max_h / sh) * allow_overflow
    scale = min(fit, fit * rand_range(rng, cfg["scale_jitter"]))
    nw = max(4, int(sw * scale))
    nh = max(4, int(sh * scale))
    return sig.resize((nw, nh), LANCZOS)


def sig_content_bbox(sig, thr=16):
    """Caixa do conteudo (alpha>thr) dentro do RGBA."""
    a = sig.split()[3].point(lambda v: 255 if v > thr else 0)
    return a.getbbox()  # (l,t,r,b) ou None


def place_signature(page, sig, x, y):
    """Cola sig em (x,y) e retorna a bbox em pixels (x0,y0,x1,y1) clipada à pagina."""
    if sig is None:
        return None
    cb = sig_content_bbox(sig)
    if cb is None:
        return None
    W, H = page.size
    x0 = clamp(int(x) + cb[0], 0, W); y0 = clamp(int(y) + cb[1], 0, H)
    x1 = clamp(int(x) + cb[2], 0, W); y1 = clamp(int(y) + cb[3], 0, H)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None                       # quase fora da pagina: NAO pinta (evita tinta sem label)
    page.paste(sig, (int(x), int(y)), sig)
    return (x0, y0, x1, y1)


# ===========================================================================
#  GERADORES DE DOCUMENTO  (cada um devolve (img_rgba, [bboxes_px]))
# ===========================================================================
def _name_font(fp, rng, base_size, cjk):
    """Fonte para o nome 'preenchido': as vezes manuscrita (so latim)."""
    if (not cjk) and rng.random() < 0.45:
        return fp.pick(rng, "hand", base_size * rng.uniform(1.0, 1.3), cjk=False)
    return fp.pick(rng, "body", base_size, cjk=cjk)


def doc_lista_horizontal(cfg, rng, fp, fk, loc, bank):
    img, draw, (W, H) = make_page(cfg, rng, "portrait", fp=fp)   # paisagem tem template proprio
    cjk = loc["cjk"]
    ink = (30, 30, 38)
    mx = int(W * 0.07)
    theme = make_theme(rng)
    fullness = sample_fullness(rng, cfg)
    title_font = fp.pick(rng, "title", W * 0.028, cjk=cjk)
    body_font = fp.pick(rng, "body", W * 0.015, cjk=cjk)
    small_font = fp.pick(rng, "body", W * 0.013, cjk=cjk)

    if rng.random() < cfg["letterhead_prob"]:
        y = draw_letterhead(img, draw, cfg, rng, fk, loc, fp, W, H, mx, theme, cjk)
    else:
        y = int(H * 0.05)
    title = rng.choice(loc["attendance_titles"])
    draw.text((mx, y), title, font=title_font, fill=ink)
    y += text_h(draw, title, title_font) + int(H * 0.016)
    info = "%s: %s    %s: %s" % (loc["label_event"], fk.catch_phrase() if hasattr(fk, "catch_phrase") else "-",
                                 loc["label_date"], fk.date())
    draw.text((mx, y), info[:90], font=small_font, fill=ink)
    y += text_h(draw, info, small_font) + int(H * 0.018)

    # Rotulo VERTICAL na margem esquerda (dados na vertical)
    if rng.random() < 0.35:
        side = "%s %s" % (loc["label_event"], fk.bothify("REF-#####"))
        sf = fp.pick(rng, "sans", W * 0.012, cjk=cjk)
        strip = render_text_strip(side, sf, theme["accent"]).rotate(90, expand=True, resample=BICUBIC)
        img.paste(strip, (max(0, int(W * 0.012)), int(H * 0.45)), strip)

    # Tabela: numero de linhas conforme densidade
    n_rows = max(3, int(round(lerp(cfg["list_rows"]["min"], cfg["list_rows"]["max"], fullness))))
    table_w = W - 2 * mx
    col_num_w = int(table_w * 0.08)
    col_name_w = int(table_w * 0.42)
    col_sig_w = table_w - col_num_w - col_name_w
    avail = H * 0.90 - y
    row_h = clamp(int(avail / (n_rows + 1)), int(H * 0.026), int(H * 0.045))
    n_rows = min(n_rows, max(1, int(avail / row_h) - 1))   # garante que as linhas caibam na pagina

    x_num = mx
    x_name = mx + col_num_w
    x_sig = mx + col_num_w + col_name_w
    header = [loc["col_num"], loc["col_name"], loc["col_signature"]]
    hdr_bg = tuple(int(c + (255 - c) * 0.82) for c in theme["accent"])  # accent suave (blend c/ branco)
    draw.rectangle([mx, y, mx + table_w, y + row_h], fill=hdr_bg, outline=ink, width=2)
    for cx, txt in [(x_num, header[0]), (x_name, header[1]), (x_sig, header[2])]:
        draw.text((cx + 8, y + row_h * 0.25), txt, font=body_font, fill=ink)
    draw.line([(x_name, y), (x_name, y + row_h * (n_rows + 1))], fill=ink, width=1)
    draw.line([(x_sig, y), (x_sig, y + row_h * (n_rows + 1))], fill=ink, width=1)
    y += row_h

    frac = lerp(cfg["list_signed_fraction"]["min"], cfg["list_signed_fraction"]["max"], fullness)
    boxes = []
    for i in range(n_rows):
        ry = y + i * row_h
        draw.rectangle([mx, ry, mx + table_w, ry + row_h], outline=ink, width=1)
        draw.text((x_num + 8, ry + row_h * 0.22), str(i + 1), font=small_font, fill=ink)
        nfont = _name_font(fp, rng, W * 0.015, cjk)
        draw.text((x_name + 10, ry + row_h * 0.18),
                  fit_text(draw, fk.name(), nfont, col_name_w - 16), font=nfont, fill=ink)
        if rng.random() < frac:
            sig = bank.get_signature(cfg)
            if sig is not None:
                sig = fit_into(sig, col_sig_w * 0.82, row_h * 0.95, rng, cfg)
                if sig is not None:
                    px = x_sig + rng.randint(10, max(11, int(col_sig_w * 0.12)))
                    py = ry + (row_h - sig.size[1]) / 2 + rng.randint(-3, 3)
                    bb = place_signature(img, sig, px, py)
                    if bb:
                        boxes.append(bb)
    add_decorations(img, draw, cfg, rng, fk, loc, fp, W, H, mx, theme, cjk, boxes=boxes)
    return img, boxes


def doc_lista_vertical(cfg, rng, fp, fk, loc, bank):
    """Lista de presenca 'na vertical': colunas por pessoa, nome e assinatura
    girados 90 graus, descendo a pagina."""
    img, draw, (W, H) = make_page(cfg, rng, "portrait", fp=fp)
    cjk = loc["cjk"]
    ink = (28, 28, 36)
    mx = int(W * 0.06)
    theme = make_theme(rng)
    title_font = fp.pick(rng, "title", W * 0.028, cjk=cjk)

    title = rng.choice(loc["attendance_titles"]) + " (" + loc["col_signature"] + ")"
    draw.text((mx, int(H * 0.04)), title, font=title_font, fill=ink)

    top = int(H * 0.12)
    bottom = int(H * 0.94)
    n_cols = rng.randint(4, 7)
    col_w = (W - 2 * mx) / n_cols
    boxes = []
    for c in range(n_cols):
        cx0 = mx + c * col_w
        # moldura da coluna
        draw.rectangle([cx0, top, cx0 + col_w, bottom], outline=ink, width=1)
        # rotulo do nome girado 90 (no topo da coluna)
        name = fk.name()
        nfont = fp.pick(rng, "body", W * 0.015, cjk=cjk)
        timg = render_text_strip(name, nfont, ink)
        timg = timg.rotate(90, expand=True, resample=BICUBIC)
        # cabe na largura da coluna?
        if timg.size[0] > col_w * 0.9:
            sc = (col_w * 0.9) / timg.size[0]
            timg = timg.resize((max(1, int(timg.size[0] * sc)), max(1, int(timg.size[1] * sc))), LANCZOS)
        img.paste(timg, (int(cx0 + (col_w - timg.size[0]) / 2), top + 12), timg)
        name_block = timg.size[1] + 24

        # assinatura girada 90 graus, ocupando o restante da coluna
        sig = bank.get_signature(cfg, base_rotation=90.0)
        if sig is not None:
            avail_h = bottom - (top + name_block) - 16
            sig = fit_into(sig, col_w * 0.8, avail_h, rng, cfg)
            if sig is not None:
                px = cx0 + (col_w - sig.size[0]) / 2 + rng.randint(-6, 6)
                py = top + name_block + rng.randint(8, max(9, int(avail_h * 0.15)))
                bb = place_signature(img, sig, px, py)
                if bb:
                    boxes.append(bb)
    add_decorations(img, draw, cfg, rng, fk, loc, fp, W, H, mx, theme, cjk, stamp=False, boxes=boxes)
    return img, boxes


# Textos do formulario de TREINAMENTO (por idioma; fallback en_US).
TRAINING_STRINGS = {
    "pt_BR": {"title": "Lista de Presença", "section_info": "Informações Gerais do Treinamento:",
              "section_part": "Participantes:", "f_course": "Curso/Treinamento",
              "f_date": "Data do Treinamento", "f_time": "Horário", "f_workload": "Carga Horária",
              "f_npart": "Nº Participantes", "q_failure": "Decorrente de Alguma Falha ou Ocorrência?",
              "yes": "Sim", "no": "Não", "f_instructor": "Nome do Instrutor",
              "f_content": "Conteúdo / Objetivos do Treinamento", "c_num": "Nº",
              "c_mat": "Matrícula", "c_name": "Nome", "c_sector": "Setor", "c_sign": "Assinatura",
              "sign_instr": "Assinatura Instrutor", "sign_hr": "Assinatura RH"},
    "en_US": {"title": "Attendance List", "section_info": "General Training Information:",
              "section_part": "Participants:", "f_course": "Course/Training",
              "f_date": "Training Date", "f_time": "Time", "f_workload": "Duration",
              "f_npart": "No. Participants", "q_failure": "Due to Any Failure or Incident?",
              "yes": "Yes", "no": "No", "f_instructor": "Instructor Name",
              "f_content": "Training Content / Objectives", "c_num": "No.",
              "c_mat": "ID", "c_name": "Name", "c_sector": "Department", "c_sign": "Signature",
              "sign_instr": "Instructor Signature", "sign_hr": "HR Signature"},
    "es_ES": {"title": "Lista de Asistencia", "section_info": "Información General de la Capacitación:",
              "section_part": "Participantes:", "f_course": "Curso/Capacitación",
              "f_date": "Fecha de la Capacitación", "f_time": "Horario", "f_workload": "Carga Horaria",
              "f_npart": "Nº Participantes", "q_failure": "Derivado de Alguna Falla o Incidencia?",
              "yes": "Sí", "no": "No", "f_instructor": "Nombre del Instructor",
              "f_content": "Contenido / Objetivos de la Capacitación", "c_num": "Nº",
              "c_mat": "Matrícula", "c_name": "Nombre", "c_sector": "Sector", "c_sign": "Firma",
              "sign_instr": "Firma del Instructor", "sign_hr": "Firma RRHH"},
    "zh_CN": {"title": "签到表", "section_info": "培训基本信息：", "section_part": "参加人员：",
              "f_course": "课程/培训", "f_date": "培训日期", "f_time": "时间", "f_workload": "课时",
              "f_npart": "参加人数", "q_failure": "是否因故障或事件引起？", "yes": "是", "no": "否",
              "f_instructor": "讲师姓名", "f_content": "培训内容 / 目标", "c_num": "序号",
              "c_mat": "工号", "c_name": "姓名", "c_sector": "部门", "c_sign": "签名",
              "sign_instr": "讲师签名", "sign_hr": "人力资源签名"},
    "fr_FR": {"title": "Liste de Présence", "section_info": "Informations Générales de la Formation:",
              "section_part": "Participants:", "f_course": "Cours/Formation",
              "f_date": "Date de la Formation", "f_time": "Horaire", "f_workload": "Durée",
              "f_npart": "Nb Participants", "q_failure": "Suite à une Panne ou un Incident?",
              "yes": "Oui", "no": "Non", "f_instructor": "Nom du Formateur",
              "f_content": "Contenu / Objectifs de la Formation", "c_num": "N°",
              "c_mat": "Matricule", "c_name": "Nom", "c_sector": "Service", "c_sign": "Signature",
              "sign_instr": "Signature Formateur", "sign_hr": "Signature RH"},
    "de_DE": {"title": "Anwesenheitsliste", "section_info": "Allgemeine Schulungsinformationen:",
              "section_part": "Teilnehmer:", "f_course": "Kurs/Schulung",
              "f_date": "Schulungsdatum", "f_time": "Uhrzeit", "f_workload": "Dauer",
              "f_npart": "Anz. Teilnehmer", "q_failure": "Aufgrund eines Fehlers oder Vorfalls?",
              "yes": "Ja", "no": "Nein", "f_instructor": "Name des Trainers",
              "f_content": "Schulungsinhalt / Ziele", "c_num": "Nr.",
              "c_mat": "Pers.-Nr.", "c_name": "Name", "c_sector": "Abteilung", "c_sign": "Unterschrift",
              "sign_instr": "Unterschrift Trainer", "sign_hr": "Unterschrift HR"},
}


def doc_lista_treinamento(cfg, rng, fp, fk, loc, bank):
    """Lista de presenca de TREINAMENTO (formulario corporativo): cabecalho com
    dois logos + titulo central, bloco de informacoes gerais com campos e
    checkboxes, tabela N/Matricula/Nome/Setor/Assinatura e assinaturas de
    Instrutor e RH no rodape."""
    img, draw, (W, H) = make_page(cfg, rng, "portrait", fp=fp)
    cjk = loc["cjk"]
    ts = TRAINING_STRINGS.get(loc["faker"], TRAINING_STRINGS["en_US"])
    theme = make_theme(rng)
    accent = theme["accent"]
    fullness = sample_fullness(rng, cfg)
    ink = (40, 48, 70)
    dark = (25, 25, 30)
    grayfield = (216, 216, 216)
    mx = int(W * 0.018)
    cw = W - 2 * mx
    boxes = []
    filled = rng.random() < 0.75      # formulario preenchido (a mao) ou em branco

    lab_font = fp.pick(rng, "sans", H * 0.0145, cjk=cjk)
    sec_font = fp.pick(rng, "sans", H * 0.020, cjk=cjk)
    val_font = _name_font(fp, rng, H * 0.0135, cjk)

    def field(x, y, w, h, value=None):
        draw.rectangle([x, y, x + w, y + h], fill=grayfield)
        if filled and value:
            txt = str(value)
            while txt and text_w(draw, txt, val_font) > w - 14:
                txt = txt[:-1]
            draw.text((x + 7, y + (h - text_h(draw, "Ag", val_font)) / 2 - 1),
                      txt, font=val_font, fill=dark)

    def checkbox(x, y, sz, marked):
        draw.rectangle([x, y, x + sz, y + sz], outline=dark, width=2)
        if marked:
            draw.line([(x + 3, y + 3), (x + sz - 3, y + sz - 3)], fill=dark, width=2)
            draw.line([(x + sz - 3, y + 3), (x + 3, y + sz - 3)], fill=dark, width=2)

    # ---------- Cabecalho: dois logos + titulo central ----------
    bar_h = int(H * 0.050)
    logo_w = int(W * 0.105)
    company = fake_brand(rng) if rng.random() < 0.7 else (fk.company() if hasattr(fk, "company") else "RH")
    initials = _company_initials(company, cjk)
    lf = fp.pick(rng, "cjk" if cjk else "sans", bar_h * 0.42, cjk=cjk)
    for lx in (mx, W - mx - logo_w):
        draw.rectangle([lx, mx, lx + logo_w, mx + bar_h], fill=accent)
        gs = int(bar_h * 0.66)
        glyph = make_logo(rng, (255, 255, 255), gs, initials, lf, ini_color=accent)
        img.paste(glyph, (lx + (logo_w - gs) // 2, mx + (bar_h - gs) // 2), glyph)
    title_font = fp.pick(rng, "sans", bar_h * 0.60, cjk=cjk)
    ttl = ts["title"]
    tw = text_w(draw, ttl, title_font)
    draw.text(((W - tw) / 2, mx + (bar_h - text_h(draw, ttl, title_font)) / 2 - 2),
              ttl, font=title_font, fill=accent)
    y = mx + bar_h + int(H * 0.012)
    draw.line([(mx, y), (W - mx, y)], fill=(120, 120, 130), width=1)
    y += int(H * 0.010)

    # ---------- Informacoes Gerais ----------
    draw.text((mx, y), ts["section_info"], font=sec_font, fill=accent)
    y += text_h(draw, ts["section_info"], sec_font) + int(H * 0.010)
    rh = int(H * 0.026)
    gap = int(H * 0.009)
    lab_w = int(cw * 0.205)
    fx = mx + lab_w
    fend = mx + cw

    # Curso/Treinamento
    draw.text((mx, y + rh * 0.18), ts["f_course"], font=lab_font, fill=ink)
    field(fx, y, fend - fx, rh, fk.catch_phrase() if hasattr(fk, "catch_phrase") else "Treinamento")
    y += rh + gap
    # Data | Horario | Carga Horaria
    draw.text((mx, y + rh * 0.18), ts["f_date"], font=lab_font, fill=ink)
    x = fx
    field(x, y, int(cw * 0.15), rh, fk.date()); x += int(cw * 0.15) + int(cw * 0.02)
    draw.text((x, y + rh * 0.18), ts["f_time"], font=lab_font, fill=ink)
    x += text_w(draw, ts["f_time"], lab_font) + 8
    field(x, y, int(cw * 0.10), rh, "%02d:%02d" % (rng.randint(7, 18), rng.choice([0, 15, 30, 45])))
    x += int(cw * 0.10) + int(cw * 0.02)
    draw.text((x, y + rh * 0.18), ts["f_workload"], font=lab_font, fill=ink)
    x += text_w(draw, ts["f_workload"], lab_font) + 8
    field(x, y, max(int(cw * 0.07), fend - x), rh, "%dh" % rng.randint(1, 40))
    y += rh + gap
    # N Participantes + pergunta falha + checkboxes
    npart = rng.randint(5, 23)
    draw.text((mx, y + rh * 0.18), ts["f_npart"], font=lab_font, fill=ink)
    field(fx, y, int(cw * 0.08), rh, str(npart))
    x = fx + int(cw * 0.08) + int(cw * 0.03)
    draw.text((x, y + rh * 0.18), ts["q_failure"], font=lab_font, fill=ink)
    x += text_w(draw, ts["q_failure"], lab_font) + int(cw * 0.015)
    bsz = int(rh * 0.5)
    mark_yes = filled and rng.random() < 0.45
    checkbox(x, y + (rh - bsz) / 2, bsz, mark_yes)
    draw.text((x + bsz + 6, y + rh * 0.18), ts["yes"], font=lab_font, fill=ink)
    x += bsz + 6 + text_w(draw, ts["yes"], lab_font) + int(cw * 0.018)
    checkbox(x, y + (rh - bsz) / 2, bsz, filled and not mark_yes)
    draw.text((x + bsz + 6, y + rh * 0.18), ts["no"], font=lab_font, fill=ink)
    y += rh + gap
    # Nome do Instrutor
    instr_name = fk.name()
    draw.text((mx, y + rh * 0.18), ts["f_instructor"], font=lab_font, fill=ink)
    field(fx, y, fend - fx, rh, instr_name)
    y += rh + gap
    # Conteudo / Objetivos (rotulo pode quebrar em 2 linhas)
    draw_wrapped(draw, (mx, y + rh * 0.05), ts["f_content"], lab_font, lab_w - 6, ink, cjk=cjk)
    box_h = int(H * 0.072)
    draw.rectangle([fx, y, fend, y + box_h], fill=grayfield)
    if filled:
        try:
            content = fk.paragraph(nb_sentences=rng.randint(2, 4))
        except Exception:
            content = ""
        draw_wrapped(draw, (fx + 8, y + 6), content, val_font, fend - fx - 16, dark, cjk=cjk)
    y += box_h + int(H * 0.012)

    # ---------- Participantes ----------
    draw.text((mx, y), ts["section_part"], font=sec_font, fill=accent)
    y += text_h(draw, ts["section_part"], sec_font) + int(H * 0.007)

    footer_h = int(H * 0.085)
    table_bottom = H - mx - footer_h - int(H * 0.012)
    c_num_w = int(cw * 0.06); c_mat_w = int(cw * 0.16)
    c_set_w = int(cw * 0.17); c_sign_w = int(cw * 0.30)
    c_name_w = cw - c_num_w - c_mat_w - c_set_w - c_sign_w
    cols = [(ts["c_num"], c_num_w), (ts["c_mat"], c_mat_w), (ts["c_name"], c_name_w),
            (ts["c_sector"], c_set_w), (ts["c_sign"], c_sign_w)]
    xs = [mx]
    for _, wcol in cols:
        xs.append(xs[-1] + wcol)

    head_font = fp.pick(rng, "sans", H * 0.0145, cjk=cjk)
    head_h = int(H * 0.026)
    n_rows = max(8, int(round(lerp(12, 23, fullness))))
    row_h = (table_bottom - y - head_h) / n_rows
    if row_h < H * 0.026:
        n_rows = max(6, int((table_bottom - y - head_h) / (H * 0.026)))
        row_h = (table_bottom - y - head_h) / n_rows
    row_h = int(row_h)

    # Cabecalho cinza
    draw.rectangle([mx, y, mx + cw, y + head_h], fill=(208, 208, 208), outline=dark, width=1)
    cxp = mx
    for name, wcol in cols:
        tw2 = text_w(draw, name, head_font)
        draw.text((cxp + (wcol - tw2) / 2, y + (head_h - text_h(draw, name, head_font)) / 2 - 1),
                  name, font=head_font, fill=dark)
        cxp += wcol
    y += head_h

    num_font = fp.pick(rng, "sans", H * 0.013, cjk=cjk)
    mat_font = fp.pick(rng, "sans", H * 0.0125, cjk=cjk)
    set_font = fp.pick(rng, "sans", H * 0.012, cjk=cjk)
    frac = lerp(cfg["list_signed_fraction"]["min"], cfg["list_signed_fraction"]["max"], fullness)
    for i in range(n_rows):
        ry = y + i * row_h
        draw.rectangle([mx, ry, mx + cw, ry + row_h], outline=(120, 120, 125), width=1)
        for xv in xs[1:-1]:
            draw.line([(xv, ry), (xv, ry + row_h)], fill=(120, 120, 125), width=1)
        nstr = str(i + 1)
        tw3 = text_w(draw, nstr, num_font)
        draw.text((xs[0] + (c_num_w - tw3) / 2, ry + (row_h - text_h(draw, nstr, num_font)) / 2 - 1),
                  nstr, font=num_font, fill=dark)
        if filled:
            draw.text((xs[1] + 7, ry + row_h * 0.24), str(fk.random_number(digits=6)),
                      font=mat_font, fill=dark)
            _nf = _name_font(fp, rng, H * 0.0135, cjk)
            draw.text((xs[2] + 7, ry + row_h * 0.18),
                      fit_text(draw, fk.name(), _nf, c_name_w - 14), font=_nf, fill=dark)
            sector = (fk.job() if hasattr(fk, "job") else loc["label_place"])
            draw.text((xs[3] + 7, ry + row_h * 0.24),
                      fit_text(draw, sector, set_font, c_set_w - 12), font=set_font, fill=dark)
            if rng.random() < frac:
                sig = bank.get_signature(cfg)
                if sig is not None:
                    sig = fit_into(sig, c_sign_w * 0.85, row_h * 0.92, rng, cfg)
                    if sig is not None:
                        px = xs[4] + rng.randint(8, max(9, int(c_sign_w * 0.12)))
                        py = ry + (row_h - sig.size[1]) / 2 + rng.randint(-2, 2)
                        bb = place_signature(img, sig, px, py)
                        if bb:
                            boxes.append(bb)

    # ---------- Rodape: Assinatura Instrutor / Assinatura RH ----------
    fy = H - mx - footer_h
    half = (cw - int(cw * 0.02)) / 2
    for k, lbl in enumerate([ts["sign_instr"], ts["sign_hr"]]):
        bx0 = mx + k * (half + int(cw * 0.02))
        draw.rectangle([bx0, fy, bx0 + half, fy + footer_h], outline=dark, width=1)
        draw.text((bx0 + 8, fy + 6), lbl, font=lab_font, fill=dark)
        if rng.random() < 0.9:
            sig = bank.get_signature(cfg)
            if sig is not None:
                sig = fit_into(sig, half * 0.7, footer_h * 0.55, rng, cfg)
                if sig is not None:
                    px = bx0 + int(half * 0.15) + rng.randint(0, 20)
                    py = fy + int(footer_h * 0.38) + rng.randint(0, 8)
                    bb = place_signature(img, sig, px, py)
                    if bb:
                        boxes.append(bb)
    add_decorations(img, draw, cfg, rng, fk, loc, fp, W, H, mx, theme, cjk, footer=False, brand=False, boxes=boxes)
    return img, boxes


def doc_lista_paisagem(cfg, rng, fp, fk, loc, bank):
    """Lista de presenca em PAISAGEM, com varios blocos de tabela lado a lado
    (muitas assinaturas)."""
    img, draw, (W, H) = make_page(cfg, rng, "landscape", fp=fp)
    cjk = loc["cjk"]
    ink = (28, 28, 36)
    mx = int(W * 0.035)
    theme = make_theme(rng)
    fullness = sample_fullness(rng, cfg)
    title_font = fp.pick(rng, "title", H * 0.040, cjk=cjk)
    small_font = fp.pick(rng, "body", H * 0.017, cjk=cjk)

    if rng.random() < cfg["letterhead_prob"]:
        y0 = draw_letterhead(img, draw, cfg, rng, fk, loc, fp, W, H, mx, theme, cjk)
    else:
        y0 = int(H * 0.06)
    title = rng.choice(loc["attendance_titles"])
    draw.text((mx, y0), title, font=title_font, fill=ink)
    y0 += text_h(draw, title, title_font) + int(H * 0.008)
    draw.text((mx, y0), "%s: %s" % (loc["label_date"], fk.date()), font=small_font, fill=ink)
    y0 += text_h(draw, "Ag", small_font) + int(H * 0.02)

    n_blocks = rng.choice([2, 2, 3])
    gap = int(W * 0.02)
    block_w = (W - 2 * mx - (n_blocks - 1) * gap) / n_blocks
    n_rows = int(round(lerp(8, 18, fullness)))
    bottom = int(H * 0.92)
    row_h = max(int(H * 0.03), min(int((bottom - y0) / (n_rows + 1)), int(H * 0.05)))
    frac = lerp(cfg["list_signed_fraction"]["min"], cfg["list_signed_fraction"]["max"], fullness)
    hdr_bg = tuple(int(c + (255 - c) * 0.82) for c in theme["accent"])  # accent suave (blend c/ branco)
    boxes = []
    counter = 1
    for b in range(n_blocks):
        bx = mx + b * (block_w + gap)
        col_num_w = int(block_w * 0.12)
        col_name_w = int(block_w * 0.46)
        col_sig_w = block_w - col_num_w - col_name_w
        xnum = bx; xname = bx + col_num_w; xsig = bx + col_num_w + col_name_w
        yy = y0
        draw.rectangle([bx, yy, bx + block_w, yy + row_h], fill=hdr_bg, outline=ink, width=2)
        for cx, txt in [(xnum, loc["col_num"]), (xname, loc["col_name"]), (xsig, loc["col_signature"])]:
            draw.text((cx + 6, yy + row_h * 0.22), txt, font=small_font, fill=ink)
        yy += row_h
        for i in range(n_rows):
            ry = yy + i * row_h
            if ry + row_h > bottom:
                break
            draw.rectangle([bx, ry, bx + block_w, ry + row_h], outline=ink, width=1)
            draw.line([(xname, ry), (xname, ry + row_h)], fill=ink, width=1)
            draw.line([(xsig, ry), (xsig, ry + row_h)], fill=ink, width=1)
            draw.text((xnum + 5, ry + row_h * 0.22), str(counter), font=small_font, fill=ink)
            nfont = _name_font(fp, rng, H * 0.019, cjk)
            draw.text((xname + 8, ry + row_h * 0.20),
                      fit_text(draw, fk.name(), nfont, col_name_w - 14), font=nfont, fill=ink)
            counter += 1
            if rng.random() < frac:
                sig = bank.get_signature(cfg)
                if sig is not None:
                    sig = fit_into(sig, col_sig_w * 0.82, row_h * 0.95, rng, cfg)
                    if sig is not None:
                        px = xsig + rng.randint(6, max(7, int(col_sig_w * 0.12)))
                        py = ry + (row_h - sig.size[1]) / 2 + rng.randint(-3, 3)
                        bb = place_signature(img, sig, px, py)
                        if bb:
                            boxes.append(bb)
    add_decorations(img, draw, cfg, rng, fk, loc, fp, W, H, mx, theme, cjk, boxes=boxes)
    return img, boxes


def doc_contrato(cfg, rng, fp, fk, loc, bank):
    img, draw, (W, H) = make_page(cfg, rng, "portrait", fp=fp, formal=True)
    cjk = loc["cjk"]
    lang = loc["faker"]
    ink = (22, 22, 28)
    mx = int(W * 0.105)
    cw = W - 2 * mx
    theme = make_theme(rng)
    fullness = sample_fullness(rng, cfg)
    dense = fullness > 0.78                       # contrato MUITO denso: fonte/entrelinha menores
    title_font = fp.pick(rng, "serif", W * 0.0235, cjk=cjk)
    head_font = fp.pick(rng, "serif", W * (0.0128 if dense else 0.0146), cjk=cjk)
    body_font = fp.pick(rng, "serif", W * (0.0122 if dense else 0.0140), cjk=cjk)
    lg = 1.26 if dense else 1.40
    cgap = int(H * (0.005 if dense else 0.009))

    K = CJ.build_contract(rng, fk, lang, fullness)   # contrato REALISTA pronto

    if rng.random() < cfg["letterhead_prob"]:
        y = draw_letterhead(img, draw, cfg, rng, fk, loc, fp, W, H, mx, theme, cjk)
    else:
        y = int(H * 0.05)
    tw = text_w(draw, K["title"], title_font)
    draw_bold(draw, ((W - tw) / 2, y), K["title"], title_font, ink)
    y += text_h(draw, K["title"], title_font) + int(H * (0.014 if dense else 0.022))

    # Partes qualificadas (justificado)
    for role, qualif in K["parties"]:
        y = draw_justified(draw, (mx, y), "%s: %s." % (role, qualif), body_font, cw, ink, cjk=cjk, line_gap=lg)
        y += int(H * 0.005)
    y += int(H * 0.004)
    y = draw_justified(draw, (mx, y), K["preamble"], body_font, cw, ink, cjk=cjk, line_gap=lg)
    y += int(H * 0.008)

    # Reserva de espaco p/ assinaturas + fecho + local/data
    n_sig = 1 if fullness < 0.34 else (2 if fullness < 0.70 else min(3, len(K["sign_roles"])))
    n_sig = max(1, min(n_sig, len(K["sign_roles"])))
    sig_top = int(H * (0.845 if dense else 0.815))
    clause_limit = sig_top - int(H * 0.072)

    for heading, bodytxt in K["clauses"]:
        need = text_h(draw, "Ag", head_font) * 1.4 + text_h(draw, "Ag", body_font) * 2.0
        if y + need > clause_limit:
            break
        draw_bold(draw, (mx, y), heading, head_font, ink)
        y += text_h(draw, heading, head_font) + int(H * 0.003)
        y = draw_justified(draw, (mx, y), bodytxt, body_font, cw, ink, cjk=cjk, line_gap=lg)
        y += cgap

    if y + text_h(draw, "Ag", body_font) * 3 < sig_top - int(H * 0.04):
        y = draw_justified(draw, (mx, y), K["closing"], body_font, cw, ink, cjk=cjk, line_gap=lg)
        y += int(H * 0.008)
    pd_y = max(y + int(H * 0.006), sig_top - int(H * 0.05))   # sempre ABAIXO do ultimo conteudo
    pd_y = min(pd_y, sig_top - int(H * 0.020))                # e ACIMA das assinaturas
    draw.text((mx, pd_y), K["place_date"], font=body_font, fill=ink)

    # Bloco de assinaturas (papeis reais do contrato: contratante/contratado/testemunha)
    boxes = []
    roles = K["sign_roles"]
    slot_w = cw / n_sig
    for k in range(n_sig):
        cx0 = mx + k * slot_w
        line_y = sig_top + int(H * 0.072)
        lx0 = cx0 + slot_w * 0.08; lx1 = cx0 + slot_w * 0.92
        draw.line([(lx0, line_y), (lx1, line_y)], fill=ink, width=2)
        nf = fp.pick(rng, "body", W * 0.0122, cjk=cjk)
        draw.text((lx0, line_y + 6), fit_text(draw, fk.name(), nf, lx1 - lx0), font=nf, fill=ink)
        draw.text((lx0, line_y + 8 + text_h(draw, "Ag", nf)),
                  fit_text(draw, roles[k % len(roles)], nf, lx1 - lx0), font=nf, fill=ink)
        sig = bank.get_signature(cfg)
        if sig is not None:
            sig = fit_into(sig, (lx1 - lx0) * 0.95, H * 0.07, rng, cfg)
            if sig is not None:
                px = lx0 + rng.randint(0, max(1, int((lx1 - lx0) * 0.1)))
                py = line_y - sig.size[1] + rng.randint(-4, 6)
                bb = place_signature(img, sig, px, py)
                if bb:
                    boxes.append(bb)
    add_decorations(img, draw, cfg, rng, fk, loc, fp, W, H, mx, theme, cjk, boxes=boxes)
    return img, boxes


def doc_formulario(cfg, rng, fp, fk, loc, bank):
    img, draw, (W, H) = make_page(cfg, rng, fp=fp)
    cjk = loc["cjk"]
    ink = (25, 25, 32)
    mx = int(W * 0.09)
    cw = W - 2 * mx
    theme = make_theme(rng)
    fullness = sample_fullness(rng, cfg)
    title_font = fp.pick(rng, "sans", W * 0.026, cjk=cjk)
    body_font = fp.pick(rng, "sans", W * 0.0155, cjk=cjk)

    if rng.random() < cfg["letterhead_prob"]:
        y = draw_letterhead(img, draw, cfg, rng, fk, loc, fp, W, H, mx, theme, cjk)
    else:
        y = int(H * 0.06)
    title = rng.choice(loc["form_titles"])
    draw.rectangle([mx, y - 8, mx + cw, y + text_h(draw, title, title_font) + 12],
                   outline=ink, width=2)
    draw.text((mx + 14, y), title, font=title_font, fill=ink)
    y += text_h(draw, title, title_font) + int(H * 0.05)

    _idlabel, _idval = CJ.format_id(rng, fk, loc["faker"], False)
    _dlong = CJ.format_date_long(fk.date_object(), loc["faker"]) if hasattr(fk, "date_object") else fk.date()
    fields = [(loc["label_name"], fk.name()),
              (loc["label_id"], _idval),
              (loc["label_date"], _dlong),
              (loc["label_place"], fk.city() if hasattr(fk, "city") else "-")]
    if fullness > 0.45:
        fields.append((loc["label_role"], fk.job() if hasattr(fk, "job") else "-"))
    if fullness > 0.70 and hasattr(fk, "phone_number"):
        fields.append(("Tel.", fk.phone_number()))
    rng.shuffle(fields)
    for lab, val in fields:
        draw.text((mx, y), lab + ":", font=body_font, fill=ink)
        lx = mx + text_w(draw, lab + ":  ", body_font)
        draw.line([(lx, y + text_h(draw, lab, body_font) + 4),
                   (mx + cw, y + text_h(draw, lab, body_font) + 4)], fill=ink, width=1)
        nf = _name_font(fp, rng, W * 0.015, cjk)
        draw.text((lx + 6, y - 2), val, font=nf, fill=ink)
        y += int(H * 0.06)

    # caixa de assinatura
    box_y = int(H * 0.80)
    draw.rectangle([mx, box_y, mx + cw, box_y + int(H * 0.13)], outline=ink, width=2)
    draw.text((mx + 10, box_y + 8), loc["label_signature"] + ":", font=body_font, fill=ink)
    boxes = []
    n_sig = clamp(rng.randint(cfg["signatures_per_doc"]["min"], cfg["signatures_per_doc"]["max"]), 1, 2)
    for k in range(n_sig):
        sig = bank.get_signature(cfg)
        if sig is None:
            continue
        sig = fit_into(sig, cw * 0.42, H * 0.10, rng, cfg)
        if sig is None:
            continue
        px = mx + int(cw * 0.12) + k * int(cw * 0.45) + rng.randint(0, 20)
        py = box_y + int(H * 0.03) + rng.randint(0, 12)
        bb = place_signature(img, sig, px, py)
        if bb:
            boxes.append(bb)
    add_decorations(img, draw, cfg, rng, fk, loc, fp, W, H, mx, theme, cjk, boxes=boxes)
    return img, boxes


def doc_carta(cfg, rng, fp, fk, loc, bank):
    img, draw, (W, H) = make_page(cfg, rng, fp=fp, formal=True)
    cjk = loc["cjk"]
    ink = (25, 25, 32)
    mx = int(W * 0.11)
    cw = W - 2 * mx
    head_font = fp.pick(rng, "serif", W * 0.024, cjk=cjk)
    body_font = fp.pick(rng, "serif", W * 0.0155, cjk=cjk)
    theme = make_theme(rng)

    if rng.random() < cfg["letterhead_prob"]:
        y = draw_letterhead(img, draw, cfg, rng, fk, loc, fp, W, H, mx, theme, cjk)
    else:
        y = int(H * 0.06)
        company = fk.company() if hasattr(fk, "company") else fk.name()
        draw.text((mx, y), company, font=head_font, fill=ink)
        y += text_h(draw, company, head_font) + int(H * 0.01)
        draw.line([(mx, y), (mx + cw, y)], fill=ink, width=2)
        y += int(H * 0.02)
    dlong = CJ.format_date_long(fk.date_object(), loc["faker"]) if hasattr(fk, "date_object") else fk.date()
    dw = text_w(draw, dlong, body_font)
    draw.text((mx + cw - dw, y), dlong, font=body_font, fill=ink)
    y += int(H * 0.05)

    salut = {"pt_BR": "Prezados senhores,", "en_US": "Dear Sir or Madam,", "es_ES": "Estimados señores,",
             "fr_FR": "Madame, Monsieur,", "de_DE": "Sehr geehrte Damen und Herren,",
             "zh_CN": "尊敬的先生/女士："}.get(loc["faker"], "Dear Sir or Madam,")
    LB = CJ.build_letter_body(rng, fk, loc["faker"])
    draw_bold(draw, (mx, y), LB["ref"], body_font, ink)
    y += text_h(draw, "Ag", body_font) + int(H * 0.018)
    draw.text((mx, y), salut, font=body_font, fill=ink)
    y += text_h(draw, "Ag", body_font) + int(H * 0.012)
    y = draw_justified(draw, (mx, y), LB["body"], body_font, cw, ink, cjk=cjk)
    y += int(H * 0.04)
    draw.text((mx, y), rng.choice(loc["letter_close"]), font=body_font, fill=ink)
    y += int(H * 0.07)

    # assinatura + nome
    boxes = []
    sig = bank.get_signature(cfg)
    if sig is not None:
        sig = fit_into(sig, cw * 0.4, H * 0.08, rng, cfg)
        if sig is not None:
            bb = place_signature(img, sig, mx + rng.randint(0, 30), y)
            if bb:
                boxes.append(bb)
                y = bb[3]
    draw.line([(mx, y + 6), (mx + int(cw * 0.4), y + 6)], fill=ink, width=1)
    draw.text((mx, y + 12), fk.name(), font=body_font, fill=ink)
    add_decorations(img, draw, cfg, rng, fk, loc, fp, W, H, mx, theme, cjk, boxes=boxes)
    return img, boxes


def doc_recibo(cfg, rng, fp, fk, loc, bank):
    img, draw, (W, H) = make_page(cfg, rng, fp=fp, formal=True)
    cjk = loc["cjk"]
    ink = (25, 25, 32)
    mx = int(W * 0.12)
    cw = W - 2 * mx
    theme = make_theme(rng)
    title_font = fp.pick(rng, "serif", W * 0.034, cjk=cjk)
    body_font = fp.pick(rng, "serif", W * 0.018, cjk=cjk)

    R = CJ.build_receipt(rng, fk, loc["faker"])
    if rng.random() < cfg["letterhead_prob"] * 0.6:
        y = draw_letterhead(img, draw, cfg, rng, fk, loc, fp, W, H, mx, theme, cjk)
    else:
        y = int(H * 0.11)
    title = loc["receipt_title"]
    tw = text_w(draw, title, title_font)
    draw_bold(draw, ((W - tw) / 2, y), title, title_font, ink)
    y += text_h(draw, title, title_font) + int(H * 0.025)
    vfont = fp.pick(rng, "serif", W * 0.023, cjk=cjk)
    draw_bold(draw, (mx, y), "%s: %s" % (loc["label_amount"], R["amount"]), vfont, ink)
    y += text_h(draw, "Ag", vfont) + int(H * 0.03)
    y = draw_justified(draw, (mx, y), R["body"], body_font, cw, ink, cjk=cjk)
    y += int(H * 0.03)
    draw.text((mx, y), R["place_date"], font=body_font, fill=ink)

    line_y = int(H * 0.78)
    draw.line([(mx + cw * 0.22, line_y), (mx + cw * 0.78, line_y)], fill=ink, width=2)
    nf = fp.pick(rng, "body", W * 0.014, cjk=cjk)
    draw.text((mx + cw * 0.22, line_y + 8), fit_text(draw, fk.name(), nf, cw * 0.56), font=nf, fill=ink)

    boxes = []
    sig = bank.get_signature(cfg)
    if sig is not None:
        sig = fit_into(sig, cw * 0.5, H * 0.085, rng, cfg)
        if sig is not None:
            px = mx + cw * 0.27 + rng.randint(0, 30)
            py = line_y - sig.size[1] + rng.randint(-4, 6)
            bb = place_signature(img, sig, px, py)
            if bb:
                boxes.append(bb)
    add_decorations(img, draw, cfg, rng, fk, loc, fp, W, H, mx, theme, cjk, boxes=boxes)
    return img, boxes


def doc_ata(cfg, rng, fp, fk, loc, bank):
    img, draw, (W, H) = make_page(cfg, rng, fp=fp)
    cjk = loc["cjk"]
    ink = (25, 25, 32)
    mx = int(W * 0.10)
    cw = W - 2 * mx
    title_font = fp.pick(rng, "serif", W * 0.026, cjk=cjk)
    body_font = fp.pick(rng, "serif", W * 0.0155, cjk=cjk)
    theme = make_theme(rng)
    fullness = sample_fullness(rng, cfg)

    if rng.random() < cfg["letterhead_prob"]:
        y = draw_letterhead(img, draw, cfg, rng, fk, loc, fp, W, H, mx, theme, cjk)
    else:
        y = int(H * 0.06)
    title = "%s - %s" % (loc["minutes_title"], fk.date())
    draw.text((mx, y), title, font=title_font, fill=ink)
    y += text_h(draw, title, title_font) + int(H * 0.02)
    MN = CJ.build_minutes(rng, fk, loc["faker"])
    y = draw_justified(draw, (mx, y), MN["intro"], body_font, cw, ink, cjk=cjk)
    y += int(H * 0.006)
    for it in MN["items"]:
        if y > H * 0.46:
            break
        y = draw_wrapped(draw, (mx + int(W * 0.02), y), "- " + it, body_font, cw - int(W * 0.02), ink, cjk=cjk)
    y = draw_justified(draw, (mx, y + int(H * 0.006)), MN["delib"], body_font, cw, ink, cjk=cjk)
    y += int(H * 0.012)
    draw.text((mx, y), loc["present_label"], font=body_font, fill=ink)
    y += int(H * 0.03)

    # multiplas assinaturas em grade
    n_sig = clamp(int(round(lerp(2, 6, fullness))), 2, 6)
    per_row = 2 if n_sig <= 4 else 3
    boxes = []
    cell_w = cw / per_row
    cell_h = int(H * 0.10)
    start_y = max(y, int(H * 0.62))
    for k in range(n_sig):
        rrow = k // per_row
        ccol = k % per_row
        cx0 = mx + ccol * cell_w
        cy0 = start_y + rrow * (cell_h + int(H * 0.02))
        if cy0 + cell_h > H * 0.96:
            break
        line_y = cy0 + int(cell_h * 0.7)
        draw.line([(cx0 + cell_w * 0.08, line_y), (cx0 + cell_w * 0.85, line_y)], fill=ink, width=1)
        nf = fp.pick(rng, "body", W * 0.013, cjk=cjk)
        draw.text((cx0 + cell_w * 0.08, line_y + 6), fk.name(), font=nf, fill=ink)
        sig = bank.get_signature(cfg)
        if sig is not None:
            sig = fit_into(sig, cell_w * 0.7, cell_h * 0.62, rng, cfg)
            if sig is not None:
                px = cx0 + cell_w * 0.1 + rng.randint(0, 20)
                py = line_y - sig.size[1] + rng.randint(-3, 5)
                bb = place_signature(img, sig, px, py)
                if bb:
                    boxes.append(bb)
    add_decorations(img, draw, cfg, rng, fk, loc, fp, W, H, mx, theme, cjk, boxes=boxes)
    return img, boxes


def render_text_strip(text, font, fill):
    """Renderiza um texto curto num RGBA justo (para rotacionar)."""
    tmp = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    d = ImageDraw.Draw(tmp)
    bb = d.textbbox((0, 0), text, font=font)
    w = max(1, bb[2] - bb[0] + 6)
    h = max(1, bb[3] - bb[1] + 6)
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d2 = ImageDraw.Draw(out)
    d2.text((3 - bb[0], 3 - bb[1]), text, font=font, fill=fill)
    return out


# ===========================================================================
#  CARIMBO DE RECEBIMENTO ("Recebi e conferi...") + assinatura do responsavel
# ===========================================================================
STAMP_RECEIPT = {
    "pt_BR": {"phrase": "Recebi e conferi os materiais e/ou serviços constantes na presente nota fiscal",
              "em": "Em", "resp": "Responsável",
              "orgs": ["S M G A", "ALMOXARIFADO", "SETOR DE COMPRAS", "RECEBIMENTO",
                       "DEPTO. FISCAL", "PROTOCOLO GERAL", "CONFERÊNCIA"]},
    "en_US": {"phrase": "Received and checked the materials and/or services listed on this invoice",
              "em": "On", "resp": "Responsible",
              "orgs": ["RECEIVING DEPT.", "WAREHOUSE", "PURCHASING", "STOCK CONTROL", "MAIL ROOM"]},
    "es_ES": {"phrase": "Recibí y verifiqué los materiales y/o servicios que constan en la presente factura",
              "em": "El", "resp": "Responsable",
              "orgs": ["ALMACÉN", "COMPRAS", "RECEPCIÓN", "REGISTRO", "DPTO. FISCAL"]},
    "fr_FR": {"phrase": "Reçu et vérifié les matériels et/ou services figurant sur la présente facture",
              "em": "Le", "resp": "Responsable",
              "orgs": ["RÉCEPTION", "MAGASIN", "ACHATS", "ENREGISTREMENT", "SERVICE FISCAL"]},
    "de_DE": {"phrase": "Waren und/oder Leistungen gemäß vorliegender Rechnung erhalten und geprüft",
              "em": "Am", "resp": "Verantwortlich",
              "orgs": ["WARENEINGANG", "LAGER", "EINKAUF", "REGISTRATUR", "POSTSTELLE"]},
    "zh_CN": {"phrase": "已收到并核对本发票所列材料及/或服务",
              "em": "日期", "resp": "负责人",
              "orgs": ["收货部", "仓库", "采购部", "登记处", "财务科"]},
}


def _stamp_org(rng, ST):
    if rng.random() < 0.45:
        return " ".join(rng.choice("ABCDEFGHIJLMNOPRSTUV") for _ in range(rng.randint(3, 4)))
    return rng.choice(ST["orgs"])


def _place_receipt_stamp(img, rng, fp, fk, base_sig, cfg, ST, W, H, cx, cy, cjk):
    """Desenha UM carimbo de 'Recebi e conferi...' inclinado em (cx,cy), com a
    assinatura do responsavel por cima. Retorna a bbox (px) da ASSINATURA (ou None)."""
    sw = int(W * rng.uniform(0.30, 0.40))
    sh = int(sw * 0.66)
    base = rng.choice([(78, 82, 156), (60, 70, 150), (44, 44, 64), (96, 60, 140)])
    sink = base + (rng.randint(150, 210),)            # tinta de almofada (semi-transparente)
    org_font = fp.pick(rng, "serif", sw * 0.085, cjk=cjk)
    body_font = fp.pick(rng, "serif", sw * 0.050, cjk=cjk)
    layer = Image.new("RGBA", (sw, sh), (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)
    cxl = sw / 2.0
    y = int(sh * 0.04)
    org = _stamp_org(rng, ST)
    ld.text((cxl - text_w(ld, org, org_font) / 2, y), org, font=org_font, fill=sink)
    y += text_h(ld, org, org_font) + int(sh * 0.05)
    for ln in wrap_text(ld, ST["phrase"], body_font, sw * 0.95, cjk=cjk)[:3]:
        ld.text((cxl - text_w(ld, ln, body_font) / 2, y), ln, font=body_font, fill=sink)
        y += int(text_h(ld, "Ag", body_font) * 1.18)
    # linha "Em  DD/MM/AA" (data manuscrita em azul)
    d = fk.date_object() if hasattr(fk, "date_object") else None
    dt = "%02d/%02d/%02d" % (d.day if d else 1, d.month if d else 1, (d.year % 100) if d else 24)
    em = ST["em"] + " "
    hand = fp.pick(rng, "hand", body_font.size * 1.15) if not cjk else body_font
    ew = text_w(ld, em, body_font); dw = text_w(ld, dt, hand)
    xs = cxl - (ew + dw) / 2
    ld.text((xs, y), em, font=body_font, fill=sink)
    ld.text((xs + ew, y - 2), dt, font=hand, fill=(35, 45, 150, 235))
    y += int(text_h(ld, "Ag", body_font) * 1.1 + sh * 0.16)
    ld.line([(cxl - sw * 0.32, y), (cxl + sw * 0.32, y)], fill=sink, width=2)
    ld.text((cxl - text_w(ld, ST["resp"], body_font) / 2, y + int(sh * 0.02)), ST["resp"], font=body_font, fill=sink)
    # assinatura do responsavel sobre a linha
    mask = Image.new("L", (sw, sh), 0)
    if base_sig is not None:
        sig = fit_into(base_sig, sw * 0.64, sh * 0.32, rng, cfg)
        if sig is not None:
            sx = int(cxl - sig.size[0] / 2 + rng.randint(-8, 8))
            sy = int(y - sig.size[1] * 0.85 + rng.randint(-4, 4))
            layer.paste(sig, (sx, sy), sig)
            mask.paste(sig.split()[3], (sx, sy))
    # carimbo aplicado a mao -> rotacao; assinatura gira junto
    ang = rng.uniform(-9, 9)
    rl = layer.rotate(ang, expand=True, resample=BICUBIC)
    rm = mask.rotate(ang, expand=True, resample=BICUBIC)
    px = int(cx - rl.width / 2); py = int(cy - rl.height / 2)
    img.paste(rl, (px, py), rl)
    bbm = rm.point(lambda v: 255 if v > 16 else 0).getbbox()
    if bbm is None:
        return None
    x0 = clamp(px + bbm[0], 0, W); y0 = clamp(py + bbm[1], 0, H)
    x1 = clamp(px + bbm[2], 0, W); y1 = clamp(py + bbm[3], 0, H)
    return (x0, y0, x1, y1) if (x1 - x0 >= 3 and y1 - y0 >= 3) else None


def doc_carimbo_recebimento(cfg, rng, fp, fk, loc, bank):
    """Pagina escaneada (estilo nota fiscal) com varios CARIMBOS de 'Recebi e
    conferi...' aplicados inclinados, cada um assinado pelo MESMO responsavel."""
    img, draw, (W, H) = make_page(cfg, rng, "portrait", fp=fp)
    cjk = loc["cjk"]
    ST = STAMP_RECEIPT.get(loc["faker"], STAMP_RECEIPT["en_US"])
    theme = make_theme(rng)
    fullness = sample_fullness(rng, cfg)

    # fundo faint sugerindo um documento/nota fiscal
    if rng.random() < 0.6:
        hf = fp.pick(rng, "serif", W * 0.022, cjk=cjk)
        head = (fk.company() if hasattr(fk, "company") else "NOTA FISCAL")
        draw.text((int(W * 0.10), int(H * 0.05)), head, font=hf, fill=(170, 170, 176))
        for yy in range(int(H * 0.12), int(H * 0.9), int(H * 0.055)):
            draw.line([(int(W * 0.08), yy), (int(W * 0.92), yy)], fill=(226, 226, 230), width=1)

    base_sig = bank.get_signature(cfg)                # MESMO responsavel em todos os carimbos
    n = clamp(int(round(lerp(1, 4, fullness))), 1, 4)
    boxes = []
    slots = [(c, r) for r in range(3) for c in range(2)]
    rng.shuffle(slots)
    for k in range(n):
        c, r = slots[k % len(slots)]
        cx = int(W * (0.28 + c * 0.44) + rng.randint(-int(W * 0.05), int(W * 0.05)))
        cy = int(H * (0.20 + r * 0.27) + rng.randint(-int(H * 0.03), int(H * 0.03)))
        bb = _place_receipt_stamp(img, rng, fp, fk, base_sig, cfg, ST, W, H, cx, cy, cjk)
        if bb:
            boxes.append(bb)
    add_decorations(img, draw, cfg, rng, fk, loc, fp, W, H, int(W * 0.05), theme, cjk,
                    footer=False, stamp=False, boxes=boxes)
    return img, boxes


# ===========================================================================
#  FOLHA DE PONTO (mesma pessoa assina varios "pontos" no mesmo documento)
# ===========================================================================
TIMESHEET = {
    "pt_BR": {"titles": ["FOLHA DE PONTO", "CONTROLE DE FREQUÊNCIA", "REGISTRO DE PONTO"],
              "emp": "Funcionário", "period": "Mês/Ano", "role": "Cargo",
              "c_day": "Dia", "c_in": "Entrada", "c_out": "Saída", "c_sign": "Assinatura"},
    "en_US": {"titles": ["TIMESHEET", "ATTENDANCE RECORD", "TIME RECORD"],
              "emp": "Employee", "period": "Month/Year", "role": "Position",
              "c_day": "Day", "c_in": "In", "c_out": "Out", "c_sign": "Signature"},
    "es_ES": {"titles": ["HOJA DE ASISTENCIA", "CONTROL HORARIO", "REGISTRO DE JORNADA"],
              "emp": "Empleado", "period": "Mes/Año", "role": "Cargo",
              "c_day": "Día", "c_in": "Entrada", "c_out": "Salida", "c_sign": "Firma"},
    "fr_FR": {"titles": ["FEUILLE DE POINTAGE", "RELEVÉ D'HEURES"],
              "emp": "Employé", "period": "Mois/Année", "role": "Poste",
              "c_day": "Jour", "c_in": "Entrée", "c_out": "Sortie", "c_sign": "Signature"},
    "de_DE": {"titles": ["STUNDENZETTEL", "ANWESENHEITSNACHWEIS"],
              "emp": "Mitarbeiter", "period": "Monat/Jahr", "role": "Position",
              "c_day": "Tag", "c_in": "Kommen", "c_out": "Gehen", "c_sign": "Unterschrift"},
    "zh_CN": {"titles": ["考勤表", "签到记录"],
              "emp": "员工", "period": "月份", "role": "职务",
              "c_day": "日期", "c_in": "上班", "c_out": "下班", "c_sign": "签名"},
}


def _ts_time(rng, base_h, base_m=0):
    m = base_m + rng.randint(-10, 10); h = base_h
    h += m // 60; m %= 60
    return "%02d:%02d" % (h % 24, m)


def doc_folha_ponto(cfg, rng, fp, fk, loc, bank):
    """Folha de ponto: a MESMA pessoa registra (assina) o ponto em varios dias."""
    img, draw, (W, H) = make_page(cfg, rng, "portrait", fp=fp)
    cjk = loc["cjk"]; ink = (30, 30, 38); mx = int(W * 0.05); cw = W - 2 * mx
    theme = make_theme(rng); fullness = sample_fullness(rng, cfg)
    TS = TIMESHEET.get(loc["faker"], TIMESHEET["en_US"])
    title_font = fp.pick(rng, "title", W * 0.028, cjk=cjk)
    body_font = fp.pick(rng, "body", W * 0.0135, cjk=cjk)
    small_font = fp.pick(rng, "body", W * 0.012, cjk=cjk)

    if rng.random() < cfg["letterhead_prob"]:
        y = draw_letterhead(img, draw, cfg, rng, fk, loc, fp, W, H, mx, theme, cjk)
    else:
        y = int(H * 0.05)
    draw.text((mx, y), rng.choice(TS["titles"]), font=title_font, fill=ink)
    y += text_h(draw, "Ag", title_font) + int(H * 0.014)
    emp_name = fk.name()
    info = "%s: %s    %s: %02d/%04d    %s: %s" % (
        TS["emp"], emp_name, TS["period"], rng.randint(1, 12), rng.randint(2018, 2025),
        TS["role"], (fk.job() if hasattr(fk, "job") else "-"))
    draw.text((mx, y), fit_text(draw, info, small_font, cw), font=small_font, fill=ink)
    y += text_h(draw, "Ag", small_font) + int(H * 0.018)

    double = rng.random() < 0.5                       # dois turnos (manha/tarde) ou um
    tcols = ([TS["c_in"], TS["c_out"], TS["c_in"], TS["c_out"]] if double else [TS["c_in"], TS["c_out"]])
    day_w = int(cw * 0.08); sig_w = int(cw * (0.30 if double else 0.40))
    t_w = (cw - day_w - sig_w) / len(tcols)
    xs = [mx, mx + day_w] + [mx + day_w + int((i + 1) * t_w) for i in range(len(tcols))]
    x_sig = mx + day_w + int(len(tcols) * t_w)

    n_rows = max(8, int(round(lerp(14, 26, fullness))))
    head_h = int(H * 0.026)
    bottom = int(H * 0.93)
    row_h = clamp(int((bottom - y - head_h) / (n_rows + 1)), int(H * 0.024), int(H * 0.04))
    n_rows = min(n_rows, max(1, int((bottom - y - head_h) / row_h) - 1))

    hdr_bg = tuple(int(c + (255 - c) * 0.82) for c in theme["accent"])
    headers = [TS["c_day"]] + tcols + [TS["c_sign"]]
    xcols = [mx, mx + day_w] + [mx + day_w + int((i + 1) * t_w) for i in range(len(tcols) - 1)] + [x_sig, mx + cw]
    draw.rectangle([mx, y, mx + cw, y + head_h], fill=hdr_bg, outline=ink, width=2)
    for i, htxt in enumerate(headers):
        draw.text((xcols[i] + 5, y + head_h * 0.22), fit_text(draw, htxt, small_font, (xcols[i + 1] - xcols[i]) - 8),
                  font=small_font, fill=ink)
    y += head_h

    base_sig = bank.get_signature(cfg)                # MESMA pessoa em todos os pontos
    frac = lerp(0.72, 1.0, fullness)
    boxes = []
    for i in range(n_rows):
        ry = y + i * row_h
        draw.rectangle([mx, ry, mx + cw, ry + row_h], outline=(120, 120, 125), width=1)
        for xv in xcols[1:-1]:
            draw.line([(xv, ry), (xv, ry + row_h)], fill=(120, 120, 125), width=1)
        draw.text((mx + 6, ry + row_h * 0.22), str(i + 1), font=small_font, fill=ink)
        signed = rng.random() < frac
        if signed:
            times = ([_ts_time(rng, 8), _ts_time(rng, 12), _ts_time(rng, 13), _ts_time(rng, 17, 30)]
                     if double else [_ts_time(rng, 8), _ts_time(rng, 17, 30)])
            for j, tt in enumerate(times):
                draw.text((xcols[1 + j] + 6, ry + row_h * 0.22), tt, font=small_font, fill=ink)
            if base_sig is not None:
                sig = fit_into(base_sig, sig_w * 0.82, row_h * 0.92, rng, cfg)
                if sig is not None:
                    px = x_sig + rng.randint(8, max(9, int(sig_w * 0.12)))
                    py = ry + (row_h - sig.size[1]) / 2 + rng.randint(-2, 2)
                    bb = place_signature(img, sig, px, py)
                    if bb:
                        boxes.append(bb)
    add_decorations(img, draw, cfg, rng, fk, loc, fp, W, H, mx, theme, cjk, boxes=boxes)
    return img, boxes


def doc_declaracao(cfg, rng, fp, fk, loc, bank):
    """Declaracao/atestado formal: texto centrado e UMA assinatura ao final."""
    img, draw, (W, H) = make_page(cfg, rng, "portrait", fp=fp, formal=True)
    cjk = loc["cjk"]; lang = loc["faker"]; ink = (22, 22, 28); mx = int(W * 0.13); cw = W - 2 * mx
    theme = make_theme(rng)
    title_font = fp.pick(rng, "serif", W * 0.032, cjk=cjk)
    body_font = fp.pick(rng, "serif", W * 0.0165, cjk=cjk)
    D = CJ.build_declaration(rng, fk, lang)
    if rng.random() < cfg["letterhead_prob"]:
        y = draw_letterhead(img, draw, cfg, rng, fk, loc, fp, W, H, mx, theme, cjk)
    else:
        y = int(H * 0.11)
    tw = text_w(draw, D["title"], title_font)
    draw_bold(draw, ((W - tw) / 2, y), D["title"], title_font, ink)
    y += text_h(draw, D["title"], title_font) + int(H * 0.055)
    y = draw_justified(draw, (mx, y), D["body"], body_font, cw, ink, cjk=cjk, line_gap=1.7)
    y += int(H * 0.05)
    pdw = text_w(draw, D["place_date"], body_font)
    draw.text(((W - pdw) / 2, min(y, int(H * 0.66))), D["place_date"], font=body_font, fill=ink)

    boxes = []
    cxc = W / 2.0
    line_y = int(H * 0.80)
    draw.line([(cxc - cw * 0.22, line_y), (cxc + cw * 0.22, line_y)], fill=ink, width=2)
    nf = fp.pick(rng, "body", W * 0.0135, cjk=cjk)
    nm = fk.name()
    draw.text((cxc - text_w(draw, nm, nf) / 2, line_y + 8), nm, font=nf, fill=ink)
    sig = bank.get_signature(cfg)
    if sig is not None:
        sig = fit_into(sig, cw * 0.42, H * 0.08, rng, cfg)
        if sig is not None:
            px = cxc - sig.size[0] / 2 + rng.randint(-15, 15)
            py = line_y - sig.size[1] + rng.randint(-4, 6)
            bb = place_signature(img, sig, int(px), int(py))
            if bb:
                boxes.append(bb)
    add_decorations(img, draw, cfg, rng, fk, loc, fp, W, H, mx, theme, cjk, boxes=boxes)
    return img, boxes


CHECK_TEXT = {
    "pt_BR": {"pay": "Pague por este cheque a quantia de", "to": "a", "sign": "Assinatura"},
    "en_US": {"pay": "Pay against this check the amount of", "to": "to", "sign": "Signature"},
    "es_ES": {"pay": "Páguese por este cheque la cantidad de", "to": "a", "sign": "Firma"},
    "fr_FR": {"pay": "Payez contre ce chèque la somme de", "to": "à", "sign": "Signature"},
    "de_DE": {"pay": "Zahlen Sie gegen diesen Scheck den Betrag von", "to": "an", "sign": "Unterschrift"},
    "zh_CN": {"pay": "凭此支票支付金额", "to": "收款人", "sign": "签名"},
}


def doc_cheque(cfg, rng, fp, fk, loc, bank):
    """Cheque bancario (paisagem): banco, valor, beneficiario, data e assinatura."""
    img, draw, (W, H) = make_page(cfg, rng, "landscape", fp=fp)
    cjk = loc["cjk"]; lang = loc["faker"]; theme = make_theme(rng); accent = theme["accent"]
    ink = (28, 32, 56)
    CH = CHECK_TEXT.get(lang, CHECK_TEXT["en_US"])
    bw = int(W * 0.80); bh = int(bw * 0.40)
    bx = (W - bw) // 2; by = int(H * 0.22)
    draw.rectangle([bx, by, bx + bw, by + bh],
                   fill=tuple(int(c + (255 - c) * 0.90) for c in accent), outline=accent, width=3)
    guil = tuple(int(c + (255 - c) * 0.82) for c in accent)
    for i in range(by + 8, by + bh - 6, 7):           # guilloche faint
        draw.line([(bx + 6, i), (bx + bw - 6, i)], fill=guil, width=1)
    pad = int(bh * 0.08)
    bf = fp.pick(rng, "serif", bh * 0.12, cjk=cjk)
    draw.text((bx + pad, by + pad), fake_brand(rng), font=bf, fill=accent)
    sf = fp.pick(rng, "sans", bh * 0.072, cjk=cjk)
    draw.text((bx + bw - pad - int(bw * 0.30), by + pad),
              "No %06d   Ag %04d" % (rng.randint(1, 999999), rng.randint(1, 9999)), font=sf, fill=ink)
    value = round(rng.uniform(100, 90000), 2)
    cf = fp.pick(rng, "serif", bh * 0.075, cjk=cjk)
    hand = fp.pick(rng, "hand", bh * 0.10) if not cjk else cf
    vbx0 = int(bx + bw - pad - bw * 0.26)
    draw.rectangle([vbx0, int(by + bh * 0.24), int(bx + bw - pad), int(by + bh * 0.40)], outline=ink, width=2)
    draw.text((vbx0 + 8, int(by + bh * 0.26)), "**" + CJ.format_currency(value, lang),
              font=fp.pick(rng, "serif", bh * 0.10, cjk=cjk), fill=ink)
    # quantia por extenso (manuscrito) sobre a linha
    y1 = int(by + bh * 0.46)
    draw.text((bx + pad, y1), CH["pay"], font=cf, fill=ink)
    ext = CJ.valor_extenso(value, lang) or CJ.format_currency(value, lang)
    draw.text((bx + pad + 4, int(y1 + bh * 0.10)), ext[:70], font=hand, fill=(35, 45, 150))
    draw.line([(bx + pad, int(y1 + bh * 0.22)), (int(bx + bw - pad), int(y1 + bh * 0.22))], fill=ink, width=1)
    # beneficiario
    y2 = int(by + bh * 0.70)
    draw.text((bx + pad, y2), CH["to"], font=cf, fill=ink)
    tox = bx + pad + text_w(draw, CH["to"] + "  ", cf)
    draw.text((tox, y2 - 2), fk.name(), font=hand, fill=(35, 45, 150))
    cd = "%s, %s" % (fk.city() if hasattr(fk, "city") else "-",
                     CJ.format_date_long(fk.date_object(), lang) if hasattr(fk, "date_object") else "-")
    draw.text((bx + pad, int(by + bh * 0.86)), cd, font=cf, fill=ink)

    boxes = []
    sx0 = int(bx + bw - pad - bw * 0.34); sx1 = int(bx + bw - pad); sly = int(by + bh - pad)
    draw.line([(sx0, sly), (sx1, sly)], fill=ink, width=1)
    draw.text(((sx0 + sx1) / 2 - text_w(draw, CH["sign"], sf) / 2, sly + 4), CH["sign"], font=sf, fill=ink)
    sig = bank.get_signature(cfg)
    if sig is not None:
        sig = fit_into(sig, (sx1 - sx0) * 0.85, bh * 0.22, rng, cfg)
        if sig is not None:
            px = sx0 + rng.randint(10, 40); py = sly - sig.size[1] + rng.randint(-4, 4)
            bb = place_signature(img, sig, int(px), int(py))
            if bb:
                boxes.append(bb)
    add_decorations(img, draw, cfg, rng, fk, loc, fp, W, H, int(W * 0.04), theme, cjk,
                    footer=False, stamp=False, boxes=boxes)
    return img, boxes


DOC_GENERATORS = {
    "lista_presenca_horizontal": doc_lista_horizontal,
    "lista_presenca_vertical":   doc_lista_vertical,
    "lista_presenca_paisagem":   doc_lista_paisagem,
    "lista_presenca_treinamento": doc_lista_treinamento,
    "contrato":                  doc_contrato,
    "formulario":                doc_formulario,
    "carta_oficial":             doc_carta,
    "recibo":                    doc_recibo,
    "ata_reuniao":               doc_ata,
    "carimbo_recebimento":       doc_carimbo_recebimento,
    "folha_ponto":               doc_folha_ponto,
    "declaracao":                doc_declaracao,
    "cheque":                    doc_cheque,
}

# Codigo curto e UNICO por tipo (usado no nome dos arquivos).
DOC_CODE = {
    "lista_presenca_horizontal": "listaH",
    "lista_presenca_vertical":   "listaV",
    "lista_presenca_paisagem":   "listaP",
    "lista_presenca_treinamento": "treino",
    "contrato":                  "contr",
    "formulario":                "form",
    "carta_oficial":             "carta",
    "recibo":                    "recibo",
    "ata_reuniao":               "ata",
    "carimbo_recebimento":       "carimbo",
    "folha_ponto":               "ponto",
    "declaracao":                "declar",
    "cheque":                    "cheque",
}


# ===========================================================================
#  PIPELINE PRINCIPAL
# ===========================================================================
def yolo_line(bbox, W, H, cls=0):
    x0, y0, x1, y1 = bbox
    cx = ((x0 + x1) / 2) / W
    cy = ((y0 + y1) / 2) / H
    w = (x1 - x0) / W
    h = (y1 - y0) / H
    return "%d %.6f %.6f %.6f %.6f" % (cls, cx, cy, w, h)


def get_faker(language):
    from faker import Faker
    try:
        return Faker(LOCALES[language]["faker"])
    except Exception:
        return Faker("en_US")


def pristine_cfg(cfg):
    """Variante 'perfeita': documento LIMPO, nitido e bem legivel, papel bonito e
    tinta forte, SEM nenhuma degradacao (scan/ruido/manchas/dobra/etc.)."""
    p = copy.deepcopy(cfg)
    for k in ("crumple_prob", "yellowing_prob", "stain_prob", "torn_prob", "fold_prob",
              "finish_prob", "scratch_prob", "defect_prob", "bc_prob", "lightburst_prob",
              "color_cast_prob", "saturation_prob", "sepia_prob", "photocopy_prob",
              "chroma_prob", "banding_prob", "speckle_prob", "watermark_prob", "ink_feather_prob"):
        p[k] = 0.0
    p["paper_noise"] = 0.0
    for k in ("skew_prob", "perspective_prob", "shadow_prob", "edge_prob", "grayscale_prob",
              "blur_prob", "motion_blur_prob", "lowquality_prob", "jpeg_prob"):
        p["scan"][k] = 0.0
    p["paper_colors"] = {"branco": ((253, 253, 252), 3), "off_white": ((250, 249, 244), 3),
                         "marfim": ((253, 250, 238), 2), "creme": ((248, 244, 233), 2),
                         "azul_papel": ((230, 238, 247), 1)}
    p["paper_textures"] = {"liso": 4, "fibras": 3, "milimetrado": 1, "pontilhado": 1}
    p["paper_formats"] = {"A4": ((1240, 1754), 6), "carta": ((1275, 1650), 3),
                          "oficio": ((1276, 1950), 1), "A5": ((874, 1240), 1)}   # grandes/legiveis
    p["opacity_range"] = {"min": 0.80, "max": 1.0}   # tinta forte e bem legivel
    p["letterhead_prob"] = 0.85
    p["footer_prob"] = 0.60
    p["stamp_prob"] = 0.10
    p["brand_mark_prob"] = 0.25
    p["image_quality"] = 98
    return p


def generate_split(split, n_docs, cfg, rng, fp, bank, out_root, index_offset=0, show_progress=True):
    img_dir = os.path.join(out_root, "images", split)
    lbl_dir = os.path.join(out_root, "labels", split)
    meta_dir = os.path.join(out_root, "meta", split)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    if cfg.get("save_meta", True):
        os.makedirs(meta_dir, exist_ok=True)

    fakers = {lang: get_faker(lang) for lang, w in cfg["languages"].items() if w > 0}
    iterator = range(n_docs)
    if show_progress:
        try:
            from tqdm import tqdm
            iterator = tqdm(iterator, desc="  %-5s" % split, ncols=80)
        except Exception:
            pass

    neg_frac = cfg.get("negative_fraction", 0.0)
    max_retries = max(1, cfg.get("max_gen_retries", 6))
    stats = {"images": 0, "boxes": 0, "negatives": 0, "empty_positives": 0, "lost": 0,
             "pristine": 0, "errors": 0, "by_type": defaultdict(int), "by_lang": defaultdict(int)}
    err_samples = []
    pcfg = pristine_cfg(cfg) if cfg.get("pristine_fraction", 0) > 0 else None

    for i in iterator:
        make_negative = rng.random() < neg_frac    # doc sem nenhuma assinatura
        pristine = (pcfg is not None) and (rng.random() < cfg.get("pristine_fraction", 0))
        use_cfg = pcfg if pristine else cfg         # variante 'perfeita' p/ uma fracao do dataset
        img = boxes = dtype = lang = None
        for _attempt in range(max_retries):         # re-tenta se o template falhar
            _DOC_META.clear()                       # meta limpo POR tentativa (evita acumular pen_colors de tentativa falha)
            dtype = pick_weighted(rng, cfg["doc_types"])
            lang = pick_weighted(rng, cfg["languages"])
            loc = LOCALES[lang]
            fk = fakers[lang]
            bank.enabled = not make_negative
            try:
                img, boxes = DOC_GENERATORS[dtype](use_cfg, rng, fp, fk, loc, bank)
                break
            except Exception as e:
                stats["errors"] += 1
                if len(err_samples) < 3:
                    err_samples.append("%s/%s: %s" % (dtype, lang, repr(e)[:150]))
                img = None
        bank.enabled = True
        if img is None:
            continue                                # falhou apos todas as tentativas (raro)

        n_pre = len(boxes)                          # caixas ANTES do finalize
        img, boxes = finalize_page(img, boxes, use_cfg, rng)
        W, H = img.size

        # Se o doc DEVERIA ter assinaturas mas TODAS sumiram no finalize (skew/perspectiva/
        # rasgo empurraram p/ fora), a tinta ja foi pintada -> DESCARTA (nao vira falso negativo).
        if n_pre > 0 and not boxes:
            stats["lost"] += 1
            continue

        if cfg["draw_debug_boxes"]:
            dd = ImageDraw.Draw(img)
            for bb in boxes:
                dd.rectangle(bb, outline=(255, 0, 0), width=3)

        stem = "%s_%s_%s_%06d" % (split, DOC_CODE[dtype], lang[:2], i + index_offset)
        _ext = cfg["image_ext"].lower()
        _save_kw = {"quality": use_cfg["image_quality"]} if _ext in (".jpg", ".jpeg") else {}
        img.convert("RGB").save(os.path.join(img_dir, stem + cfg["image_ext"]), **_save_kw)
        with open(os.path.join(lbl_dir, stem + ".txt"), "w", encoding="utf-8") as f:
            for bb in boxes:
                f.write(yolo_line(bb, W, H) + "\n")
        if cfg.get("save_meta", True):
            _DOC_META.update({"doc_type": dtype, "language": lang, "split": split, "index": i + index_offset,
                              "n_signatures": len(boxes), "size": [W, H], "pristine": bool(pristine),
                              "negative": bool(make_negative or not boxes)})
            try:
                with open(os.path.join(meta_dir, stem + ".json"), "w", encoding="utf-8") as mf:
                    json.dump(_DOC_META, mf, ensure_ascii=False, indent=1)
            except Exception:
                pass

        stats["images"] += 1
        stats["boxes"] += len(boxes)
        stats["by_type"][dtype] += 1
        stats["by_lang"][lang] += 1
        if pristine:
            stats["pristine"] += 1
        if not boxes:                               # imagem sem assinatura (negativo)
            stats["negatives" if make_negative else "empty_positives"] += 1

    if show_progress:
        print("  -> %s: %d imagens, %d assinaturas, %d perfeitos, %d negativos, %d vazios, %d descartados, %d erros"
              % (split, stats["images"], stats["boxes"], stats["pristine"], stats["negatives"],
                 stats["empty_positives"], stats["lost"], stats["errors"]))
        if err_samples:
            print("     primeiros erros: " + " | ".join(err_samples))
    stats["by_type"] = dict(stats["by_type"])
    stats["by_lang"] = dict(stats["by_lang"])
    stats["avg_boxes"] = round(stats["boxes"] / max(1, stats["images"]), 2)
    return stats


def write_data_yaml(cfg, out_root):
    names = cfg["class_names"]
    lines = [
        "# Dataset YOLO de deteccao de assinaturas (gerado automaticamente)",
        "path: " + os.path.abspath(out_root).replace("\\", "/"),
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "nc: %d" % len(names),
        "names:",
    ]
    for i, n in enumerate(names):
        lines.append("  %d: %s" % (i, n))
    with open(os.path.join(out_root, "data.yaml"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Gerador de dataset YOLO de assinaturas")
    parser.add_argument("--smoke", action="store_true",
                        help="teste rapido: poucas imagens numa pasta separada")
    parser.add_argument("--output", default=None, help="sobrescreve output_dir")
    parser.add_argument("--train", type=int, default=None)
    parser.add_argument("--val", type=int, default=None)
    parser.add_argument("--test", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None, help="sobrescreve a seed")
    args = parser.parse_args()

    cfg = copy.deepcopy(CONFIG)           # copia profunda (preserva tuplas RGB)

    if args.smoke:
        cfg["num_docs"] = {"train": 12, "val": 4, "test": 4}
        cfg["output_dir"] = args.output or "dataset_smoke"
        cfg["draw_debug_boxes"] = True
    if args.output:
        cfg["output_dir"] = args.output
    if args.train is not None:
        cfg["num_docs"]["train"] = args.train
    if args.val is not None:
        cfg["num_docs"]["val"] = args.val
    if args.test is not None:
        cfg["num_docs"]["test"] = args.test
    if args.seed is not None:
        cfg["seed"] = args.seed

    rng = random.Random(cfg["seed"])
    np.random.seed(cfg["seed"])
    from faker import Faker
    Faker.seed(cfg["seed"])               # reprodutibilidade do TEXTO (nomes, datas, enderecos)

    fp = FontProvider(cfg["fonts_dir"])
    print("[*] Fontes -> sans:%d serif:%d hand:%d cjk:%d"
          % (len(fp.sans), len(fp.serif), len(fp.hand), len(fp.cjk)))

    banks = build_signature_banks(cfg, rng)
    out_root = cfg["output_dir"]
    os.makedirs(out_root, exist_ok=True)

    all_stats = {}
    for split in ["train", "val", "test"]:
        n = cfg["num_docs"].get(split, 0)
        if n <= 0 or len(banks[split]) == 0:
            if len(banks[split]) == 0:
                print("  [!] split '%s' sem assinaturas; pulando." % split)
            continue
        all_stats[split] = generate_split(split, n, cfg, rng, fp, banks[split], out_root)

    write_data_yaml(cfg, out_root)

    # Resumo/estatisticas do dataset (auditoria de diversidade e balanceamento).
    summary = {"seed": cfg["seed"], "class_names": cfg["class_names"], "splits": all_stats}
    try:
        with open(os.path.join(out_root, "dataset_stats.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        with open(os.path.join(out_root, "dataset_config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2, default=str)   # CONFIG efetivo usado
    except Exception:
        pass

    print("\n[OK] Dataset gerado em:", os.path.abspath(out_root))
    print("     Estatisticas em: dataset_stats.json")
    print("     Treine com: yolo detect train data=%s/data.yaml model=yolo11n.pt"
          % os.path.abspath(out_root).replace("\\", "/"))


if __name__ == "__main__":
    main()
