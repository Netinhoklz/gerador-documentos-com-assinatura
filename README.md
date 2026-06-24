<div align="center">

# 🖋️ Gerador de Dataset YOLO de Assinaturas

**Uma fábrica de documentos sintéticos para treinar um detector de assinaturas manuscritas.**

Pega assinaturas reais → extrai só o traço → repinta em dezenas de canetas → e "carimba" em documentos realistas de **13 tipos** e **6 idiomas**. Tudo já no formato **YOLO**, com **zero vazamento** entre treino/validação/teste. 🎯

![Python](https://img.shields.io/badge/python-3.8+-3776AB?logo=python&logoColor=white)
![Pillow](https://img.shields.io/badge/imagem-Pillow-5C3EE8)
![YOLO](https://img.shields.io/badge/formato-YOLO%20Ultralytics-00B894)
![Faker](https://img.shields.io/badge/texto-Faker-6C5CE7)
![idiomas](https://img.shields.io/badge/idiomas-pt%20·%20en%20·%20es%20·%20zh%20·%20fr%20·%20de-brightgreen)
![split](https://img.shields.io/badge/split-sem%20vazamento-critical)
![docs](https://img.shields.io/badge/tipos%20de%20doc-13-orange)
![feito no Brasil](https://img.shields.io/badge/feito%20no-Brasil%20🇧🇷-009C3B)

</div>

---

> Documentos que parecem **escaneados/fotografados de verdade** — amassados, tortos, manchados, com timbre, carimbo e marca d'água — e cada assinatura com sua *bounding box* certinha. Cada página sai única como um floco de neve burocrático. ❄️

## 🧭 Índice

- [🔄 Pipeline](#-pipeline)
- [📸 O que ele gera](#-o-que-ele-gera)
- [🎨 Realismo & diversidade](#-realismo--diversidade)
- [🚀 Começando](#-começando)
- [☁️ Geração em massa (Colab → Kaggle)](#️-geração-em-massa-colab--kaggle)
- [⚙️ Configuração (`CONFIG`)](#️-configuração-config)
- [📂 Estrutura de saída](#-estrutura-de-saída)
- [✅ Verificar os labels](#-verificar-os-labels)
- [🔎 Visualizador web](#-visualizador-web)
- [🏋️ Treinar](#️-treinar)
- [🧠 Por baixo do capô](#-por-baixo-do-capô)

## 🔄 Pipeline

```mermaid
flowchart LR
    A["🖊️ Assinaturas reais<br/>(Kaggle)"] --> B["✂️ Extrai só o traço<br/>(remove o fundo)"]
    B --> C["🎨 Recoloriza + opacidade<br/>(18 canetas)"]
    C --> D["📄 Carimba no documento<br/>(13 tipos · 6 idiomas)"]
    D --> E["📷 Augmenta<br/>(scan / foto / papel)"]
    E --> F["🎯 Imagem + label YOLO<br/>(sem vazamento)"]
```

As assinaturas reais vêm de **três** datasets do Kaggle — NFI [`handwritten-signatures`](https://www.kaggle.com/datasets/divyanshrai/handwritten-signatures), CEDAR [`signature-verification-dataset`](https://www.kaggle.com/datasets/robinreni/signature-verification-dataset) e [`signature-matching`](https://www.kaggle.com/datasets/mallapraveen/signature-matching). O script extrai **apenas o traço** (remove o fundo branco/claro), recoloriza em várias canetas com opacidades diferentes e cola essas assinaturas em documentos sintéticos variados, registrando as *bounding boxes*.

## 📸 O que ele gera

| &nbsp; | Tipo | Destaques |
| :--: | --- | --- |
| 📋 | **Listas de presença** | horizontal, **vertical**, **paisagem multi-coluna** e **treinamento corporativo** (Matrícula/Setor, assinaturas de Instrutor/RH) |
| 📜 | **Contratos** | texto jurídico **real**, cláusulas estruturadas, **até ~15 cláusulas** densas com sub-parágrafos, CPF/CNPJ, valor e datas por extenso, texto justificado |
| 🧾 | **Recibos** | moeda formatada + valor por extenso |
| ✉️ | **Cartas oficiais** | com `Ref.:` e corpo real |
| 🗒️ | **Atas de reunião** | pauta + deliberações |
| 🟦 | **Carimbo de recebimento** | "Recebi e conferi os materiais e/ou serviços…" aplicado **inclinado**, com data manuscrita |
| ⏰ | **Folha de ponto** | horários por dia, **a mesma pessoa** assinando o ponto em vários dias |
| 📑 | **Formulários** | campos preenchidos + assinatura |
| ✍️ | **Declarações** | texto formal + 1 assinatura |
| 🏦 | **Cheques** | valor por extenso, beneficiário, data e assinatura |

Tudo em **🇧🇷 português, 🇺🇸 inglês, 🇪🇸 espanhol, 🇨🇳 chinês, 🇫🇷 francês e 🇩🇪 alemão**. O conteúdo jurídico/realista mora em [conteudo_juridico.py](conteudo_juridico.py).

## 🎨 Realismo & diversidade

<details>
<summary><b>🧻 Papel</b> — 19 cores · 11 texturas · 11 formatos</summary>

- **19 cores:** branco, off-white, creme, reciclado, cinza, azulado, envelhecido, kraft, rosa, verde, amarelo/legal-pad, lilás, jornal, bege, salmão, azul-gelo, marfim, verde-menta…
- **11 texturas:** liso, pautado, quadriculado, **pontilhado**, **milimetrado**, fibras, manchas, margem com furos, **vinco**, **caderno**, **pergaminho**.
- **11 formatos/proporções:** A4, carta (Letter), ofício, legal, A5, A3, A6, meia-carta, quadrado, cupom (estreito) e ficha (largo) — ponderados, com troca automática **retrato ↔ paisagem**.
- **Acabamentos:** amassado, rasgado (borda recortada), amarelado/envelhecido, manchado (anéis de café, respingos), brilhoso (reflexo) e fosco.

</details>

<details>
<summary><b>🖊️ Tinta & canetas</b> — 18 cores · opacidade nunca invisível</summary>

- **18 cores de caneta** (preta, azul, azul-escuro, vermelha, verde, rosa, roxa, azul Bic, grafite/lápis, turquesa, vinho, sépia…).
- Extração da tinta como máscara **anti-aliasada e normalizada** (traço fraco vira tinta sólida — nunca some).
- **Opacidade por distribuição normal em torno de 80%**, recortada com **mínimo garantido de 50%** (pico de alpha restaurado mesmo após o "bleed") — nunca fica praticamente invisível.
- **Ângulos amplos** e **aspecto (estica x/y)** variáveis; a mesma assinatura é reusada no split sempre diferente. Pode ter **bleed/borrão** leve.

</details>

<details>
<summary><b>📷 Cara de scanner/foto</b> — a pilha completa de degradação</summary>

Página **inclinada (scan torto)** e **perspectiva** (foto inclinada) — ambas com as *bounding boxes* **recalculadas** —, amassado, dobrado, rasgado, amarelado, manchado, brilhoso/fosco, **estouro de luz**, jitter de brilho/contraste, **dominante de cor** (scanner quente/frio), sépia, saturação, **fotocópia** (alto contraste + estrias), **aberração cromática**, **bandas de fotocopiadora**, tons de cinza, vinheta, borda de scanner, **ruído gaussiano e sal-e-pimenta**, **desfoque de movimento** e **baixa qualidade** (downscale/upscale + JPEG).

</details>

<details>
<summary><b>🧱 Defeitos, rasuras & marcas</b></summary>

- **Defeitos físicos:** furos de fichário, marca de grampo, borrão de tinta, poeira.
- **Rasuras:** traço/zigue-zague cancelando texto, **corretivo branco**, **X** — sem nunca riscar por cima das assinaturas.
- **Timbre/logo**, rodapé com nº do documento e **carimbo/selo** redondo (distrator — não é rotulado como assinatura).
- **Marcas FAKE** com nomes inventados (nenhuma empresa real) e **marca d'água ao fundo** (texto diagonal repetido ou logo grande, bem suave).

</details>

<details>
<summary><b>🌗 Balanceamento</b> — densidade, negativos & subconjunto perfeito</summary>

- **Densidade variável:** documentos bem **cheios** (muitas cláusulas/linhas/2-3 assinaturas) e outros bem **vazios**.
- **Exemplos negativos:** uma fração sai **sem nenhuma assinatura** (label vazio) — reduzem falsos positivos.
- **Subconjunto "perfeito" (pristine):** uma fração sai **limpa, nítida e muito legível** (papel bonito, tinta forte, sem degradação), misturada à parte aleatória.

</details>

> 🎛️ **Tudo** acima é regulável pelo dicionário [`CONFIG`](#️-configuração-config) no topo do script.

## 🚀 Começando

```bash
pip install -r requirements.txt
```

```bash
# 🧪 Teste rápido (poucas imagens, com as boxes desenhadas para conferência):
python gerar_dataset_assinaturas.py --smoke

# 🏭 Geração completa (edite CONFIG antes para ajustar quantidades/tipos):
python gerar_dataset_assinaturas.py

# 🎚️ Sobrescrever quantidades/seed pela linha de comando:
python gerar_dataset_assinaturas.py --train 2000 --val 400 --test 400 --seed 7 --output meu_dataset
```

**Fonte das assinaturas:** por padrão o script combina bases locais do projeto (`Dataset_Signature_Final/`, `sample_Signature/` no padrão NFI-XXXYYZZZ; `sign_data/` e `custom/` no estilo CEDAR `001/` + `001_forg/`) — **~9.600 imagens brutas que viram ~4.800 únicas após o dedup**, em ~138 identidades. Se nenhuma pasta local existir, ele **baixa do Kaggle** via `kagglehub` (token em `~/.kaggle/kaggle.json`; no Windows `C:\Users\<você>\.kaggle\kaggle.json`).

Ao final, junto do dataset, é gravado um **`dataset_stats.json`** com contagens por split/tipo/idioma, negativos e erros — ótimo para auditar diversidade e balanceamento.

## ☁️ Geração em massa (Colab → Kaggle)

Tem um **notebook Colab autocontido** (`colab_gerar_e_subir_kaggle.ipynb`) que faz **tudo sozinho**: instala deps + fontes (inclusive **CJK** para chinês), embute o código, baixa as assinaturas, **gera em paralelo usando todos os núcleos** (via `multiprocessing`, com índices disjuntos por worker e split determinístico) e **publica um novo dataset no Kaggle** em *shards* `.zip`.

> ⚠️ O notebook embute a **chave da API Kaggle** — por isso ele e o `kaggle*.json` estão no [`.gitignore`](.gitignore). **Não suba esse `.ipynb` para repositório público.**

## ⚙️ Configuração (`CONFIG`)

<details>
<summary>Abrir a tabela completa de knobs</summary>

| Chave | O que controla |
|---|---|
| `num_docs` | Quantos **documentos** gerar por split (`train`/`val`/`test`). |
| `doc_types` | Quais tipos gerar e o **peso** (probabilidade). `0` desativa. Inclui `lista_presenca_horizontal`, `lista_presenca_vertical`, `lista_presenca_paisagem`, `lista_presenca_treinamento`, `contrato`, `formulario`, `carta_oficial`, `recibo`, `ata_reuniao`, `carimbo_recebimento`, `folha_ponto`, `declaracao`, `cheque`. |
| `languages` | Idiomas e pesos (`pt_BR`, `en_US`, `es_ES`, `zh_CN`, `fr_FR`, `de_DE`). |
| `pen_colors` | Cores de caneta (RGB) e pesos. |
| `opacity_range` | Opacidade da tinta: `{min, max, mean, std}`. Com `mean`/`std` → **distribuição normal** em torno de `mean` (0,80), recortada em `[min, max]`. **Piso absoluto de 50%** no código. Sem `mean` → uniforme `[min, max]`. |
| `density_weights` | Pesos de densidade: `vazio` / `medio` / `cheio` / `lotado`. |
| `negative_fraction` | Fração de documentos **sem assinatura** (exemplos negativos). |
| `pristine_fraction` | Fração do **subconjunto perfeito** (limpo/nítido/legível, papel bom, sem degradação). Padrão **0,18**. |
| `max_gen_retries` | Re-tentativas se um template falhar (garante exatamente `num_docs` imagens). |
| `signatures_per_doc` | Nº de assinaturas em contratos/formulários/cartas/recibos/atas (até 3). |
| `list_rows` / `list_signed_fraction` | Linhas das listas e fração assinada. |
| `signature_kinds` | `genuine`, `forged` ou `both`. |
| `dedup_signatures` | **Anti-leakage:** funde identidades com imagens idênticas + remove duplicatas (`True` por padrão). |
| `split_ratios` | Proporção do split **por identidade**. |
| `rotation_range_deg`, `scale_jitter`, `aspect_jitter` | Augmentação geométrica (ângulo, escala, esticamento) da MESMA assinatura. |
| `paper_formats` | **Formatos de papel** `{nome: ((larg, alt), peso)}` em px (~150 DPI). 11 formatos; a orientação troca largura↔altura. `page_sizes` é o fallback. |
| `landscape_prob` | Probabilidade de página em paisagem. |
| `letterhead_prob`, `footer_prob`, `stamp_prob` | Probabilidade de timbre/logo, rodapé e carimbo. |
| `brand_mark_prob`, `watermark_prob` | Probabilidade de logo/marca FAKE e de marca d'água ao fundo. |
| `paper_colors` | Cores de papel (RGB) e pesos. |
| `paper_textures` | Texturas de papel e pesos. |
| `crumple_prob`, `crumple_strength` | Textura de papel amassado. |
| `yellowing_prob`, `stain_prob`, `torn_prob`, `fold_prob` | Papel amarelado, manchado, rasgado e dobrado. |
| `finish_prob` | Acabamento: brilhoso ou fosco (50/50). |
| `lightburst_prob`, `bc_prob` | Estouro de luz e jitter de brilho/contraste. |
| `scratch_prob` | Rasuras: traço, zigue-zague, corretivo branco e X. |
| `defect_prob` | Defeitos físicos: furos, grampo, borrão, poeira. |
| `scan` | Efeitos de digitalização/foto: `skew_*`, `perspective_*`, `shadow_prob`, `edge_prob`, `grayscale_prob`, `blur_prob`, `motion_blur_prob`, `lowquality_*`, `jpeg_*`. |
| `draw_debug_boxes` | Desenha as caixas na imagem (depuração). |

</details>

## 📂 Estrutura de saída

```
dataset_yolo_assinaturas/
├── data.yaml
├── dataset_stats.json      # contagens por split/tipo/idioma, negativos e erros
├── images/
│   ├── train/  *.jpg
│   ├── val/    *.jpg
│   └── test/   *.jpg
└── labels/
    ├── train/  *.txt        # 1 linha por assinatura: classe cx cy w h (normalizados); vazio = negativo
    ├── val/    *.txt
    └── test/   *.txt
```

## ✅ Verificar os labels

Controle de qualidade que **lê os `.txt` do disco**, desenha as caixas sobre as imagens (overlays) e imprime um relatório (tamanhos, caixas minúsculas, fora do quadro):

```bash
python verificar_labels.py dataset_yolo_assinaturas train 16
# overlays em dataset_yolo_assinaturas/_overlay_train/
```

## 🔎 Visualizador web

Uma página para **folhear os documentos**, **ligar/desligar as labels** e ver a **configuração usada** em cada um (tipo, idioma, densidade, papel, efeitos, cores de caneta):

```bash
pip install flask
python visualizador.py dataset_yolo_assinaturas      # abra http://127.0.0.1:5000
```

- Navegue com **◀ ▶**, o slider, o campo de índice ou as **setas do teclado**.
- Alterne as *bounding boxes* no switch **"Mostrar labels"** ou com a tecla **B**.
- O painel lateral mostra os metadados por imagem (gravados em `meta/<split>/<doc>.json` quando `CONFIG["save_meta"] = True`).

## 🏋️ Treinar

```bash
pip install ultralytics
yolo detect train data=dataset_yolo_assinaturas/data.yaml model=yolo11n.pt epochs=50 imgsz=1024
```

## 🧠 Por baixo do capô

- **🔒 Sem vazamento entre splits.** O split treino/val/teste é por **identidade** (os 3 últimos dígitos `ZZZ` do padrão `NFI-XXXYYZZZ`, ou a pasta da pessoa no estilo CEDAR). Nenhuma assinatura da mesma pessoa aparece em mais de um split.
- **🤝 Genuína e falsa juntas.** A assinatura **real** de uma pessoa e a **falsificação** dela são quase idênticas — então ficam **sempre no mesmo split** (compartilham a chave `sd:NNN`/`nfi:ZZZ`). Números iguais entre datasets diferentes são **fundidos** por segurança. Dois `assert` (arquivo **e** identidade) travam a geração se algo vazar.
- **🧬 Dedup por conteúdo (anti-leakage real).** As bases reusam **a mesma assinatura sob números diferentes** (o `Dataset_Signature_Final` junta 4 sub-bases com numeração inconsistente). Antes do split, identidades que compartilham qualquer imagem **byte-idêntica** são **fundidas** numa super-identidade (union-find) e as cópias redundantes são removidas — então a mesma assinatura **nunca** cai em dois splits. No padrão, **~metade das imagens eram duplicatas**. Controlado por `CONFIG["dedup_signatures"]`.
- **🏷️ Sem colisão entre bases.** Cada chave de identidade é prefixada pela origem (`nfi:` / `sd:`), então números de pessoa repetidos em datasets diferentes **não** viram a mesma pessoa.
- **🧭 Orientação normalizada.** A extração detecta se o traço ficou **vertical** (provável imagem girada 90°) e o gira de volta para a **horizontal** (forma canônica); os templates rotacionam de novo quando o layout pede (lista vertical).
- **📐 Boxes que acompanham a geometria.** Sob *skew* e perspectiva, as *bounding boxes* são transformadas pela mesma matemática da imagem (rotação de cantos / homografia) — validado empiricamente.
- **🎲 Reprodutível.** Mesma `seed` → mesmo dataset (byte a byte), inclusive na geração paralela.

---

<div align="center">

Feito com 🖋️, ☕ e muito `Pillow`. PRs e ideias são bem-vindos!

</div>
