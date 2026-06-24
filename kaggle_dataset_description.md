# 🖋️ Detecção de Assinaturas em Documentos — Dataset Sintético (YOLO)

Um dataset **sintético e pronto para treino** no formato **YOLO (Ultralytics)** para **detectar assinaturas manuscritas em documentos**. São **70.000 imagens** de documentos realistas (contratos, listas de presença, recibos, cheques, folhas de ponto e muito mais), em **6 idiomas**, cada assinatura já com sua *bounding box* — e, o mais importante, **sem vazamento de dados (data leakage)** entre treino, validação e teste.

> Documentos que parecem **escaneados/fotografados de verdade** — tortos, amassados, manchados, com timbre, carimbo e marca d'água — para treinar um detector que funciona no mundo real.

---

## 📦 O que está incluído

| | |
|---|---|
| **Imagens** | 70.000 — **50.000 treino · 10.000 validação · 10.000 teste** |
| **Formato** | YOLO / Ultralytics (`images/` + `labels/` + `data.yaml`) |
| **Classes** | 1 — `assinatura` |
| **Label** | `classe cx cy w h` (normalizado); arquivo `.txt` **vazio = exemplo negativo** |
| **Idiomas** | 🇧🇷 PT · 🇺🇸 EN · 🇪🇸 ES · 🇨🇳 ZH · 🇫🇷 FR · 🇩🇪 DE |
| **Resolução** | variada (11 formatos de papel: A4, Carta, Ofício, Legal, A5, A3, A6, meia-carta, quadrado, cupom, ficha) |

Os arquivos vêm em **shards `.zip` por split** (ex.: `train_000.zip`, `val_000.zip`, …). Basta descompactar todos numa **mesma raiz** para reconstruir `images/{split}/…` e `labels/{split}/…`, e usar o `data.yaml` incluído.

---

## 🏗️ Como foi criado

As assinaturas **reais** vêm de **3 datasets públicos do Kaggle** (padrões **NFI** e **CEDAR** — créditos no final). Um **gerador próprio em Python** (Pillow + Faker + num2words) monta cada documento do zero:

1. **Extrai apenas o traço** de cada assinatura real — estima o nível do papel por percentil, remove o fundo branco/claro e mantém só a tinta como máscara com transparência *anti-aliased*. O traço é **normalizado** (assinatura fraca/a lápis vira tinta sólida — nunca some).
2. **Recoloriza** a tinta em **18 cores de caneta**, com **opacidade por distribuição normal em torno de 80%** (piso de **50%** — nunca fica invisível) e leve *bleed*/borrão.
3. **Monta um documento sintético** (1 de **13 tipos**) com **texto realista de verdade** — cláusulas jurídicas reais, CPF/CNPJ formatados, valores e datas por extenso (**não é *Lorem ipsum***), em 6 idiomas, sobre 19 cores e 11 texturas de papel e 11 formatos/proporções.
4. **"Carimba" as assinaturas** nas posições corretas (linhas de assinatura, campos, células de tabela) e registra a *bounding box* **exata** de cada uma.
5. **Aplica degradações de scanner/foto**: inclinação, **perspectiva** (foto torta), amassado, dobra, rasgo, amarelado, manchas, fotocópia, aberração cromática, ruído, desfoque de movimento, baixa qualidade (JPEG), estouro de luz e mais — com as caixas **recalculadas geometricamente** sob inclinação e perspectiva.

Tudo é **reprodutível** (mesma seed → mesmo dataset, byte a byte), gerado **em paralelo**, com **dedup por conteúdo** e **verificação automática de vazamento** a cada execução.

---

## 🔒 Sem data leakage — levado a sério

Detectores de assinatura costumam ter métricas **infladas** por vazamento: a mesma assinatura (ou sua falsificação quase idêntica) aparece no treino **e** no teste. Aqui isso **não acontece**, graças a **4 camadas de proteção**:

1. **Split por identidade** — a divisão treino/val/teste é por **assinante**, não por imagem. Nenhuma pessoa aparece em mais de um split.
2. **Genuína e falsa juntas** — a assinatura **real** de alguém e a **falsificação** dela são quase idênticas, então ficam **sempre no mesmo split**.
3. **Dedup por conteúdo** — as bases públicas reusam **a mesma assinatura sob números diferentes**; imagens idênticas são **fundidas** numa única identidade (≈ metade das imagens-fonte eram duplicatas).
4. **Identidade pelo escritor real** — quando o rótulo da pasta é só uma "sessão", o assinante verdadeiro é extraído do nome do arquivo.

Cada geração roda **`assert`s automáticos** e uma **auditoria de 5 vetores** (split determinístico, disjunção de identidade, genuína/falsa juntas, duplicatas exatas, quase-duplicatas) — resultado: **vazamento zero**. Suas métricas de validação/teste são **honestas**.

---

## 🎨 Diversidade (robustez de verdade)

- **13 tipos de documento:** listas de presença (horizontal, vertical, paisagem, treinamento corporativo), contratos densos (até ~15 cláusulas), formulários, cartas oficiais, recibos, atas de reunião, carimbos de recebimento, folhas de ponto, declarações e **cheques bancários**.
- **Papel:** 19 cores · 11 texturas · 11 formatos/proporções · retrato e paisagem.
- **Tinta:** 18 cores de caneta, opacidade variável, *bleed*/borrão leve.
- **Realismo de captura:** dezenas de efeitos de scanner/foto e defeitos físicos (furos, grampo, borrões, rasuras).
- **Exemplos negativos:** uma fração dos documentos sai **sem nenhuma assinatura** (label vazio) → reduz falsos positivos.
- **Subconjunto "perfeito":** uma parte sai limpa, nítida e bem legível, misturada à parte degradada.

---

## ✅ Por que usar este dataset

- 🎯 **Pronto para treinar** — formato YOLO + `data.yaml`, zero pré-processamento.
- 📈 **Grande e diverso** — 70k imagens, 6 idiomas, 13 tipos de documento, muitos formatos de papel.
- 🌍 **Generaliza para o mundo real** — degradações de scan/foto fazem o modelo aguentar documentos fotografados e escaneados de baixa qualidade.
- 🔒 **Métricas honestas** — sem leakage, o desempenho em val/test reflete generalização real.
- 🚫 **Menos falsos positivos** — exemplos negativos embutidos.
- 🔁 **Reprodutível e auditável** — pipeline determinístico e verificado.
- 🕵️ **Sem dados pessoais reais** — nomes, CPFs, valores e datas são **fictícios** (gerados); as assinaturas vêm de datasets de **pesquisa públicos**.

**Casos de uso:** detecção de assinaturas em documentos, verificação de presença de assinatura, automação documental/RPA, KYC/compliance, digitalização de arquivos.

---

## 🚀 Como usar (Ultralytics YOLO)

```bash
pip install ultralytics
# descompacte os .zip numa mesma raiz e aponte para o data.yaml
yolo detect train data=data.yaml model=yolo11n.pt epochs=50 imgsz=1024
```

```yaml
# data.yaml (incluído)
train: images/train
val:   images/val
test:  images/test
nc: 1
names: [assinatura]
```

---

## 📜 Licença

Distribuído sob a **licença MIT** — uso livre, inclusive comercial, mantendo o aviso de copyright. Os documentos, layouts, textos, degradações, rótulos e o pipeline de geração são de minha autoria.

> As **assinaturas originais** permanecem sob os termos de seus respectivos autores/datasets (links abaixo) — verifique-os para o seu caso de uso. Nenhum dado pessoal real é incluído: nomes, CPFs, valores e datas nos documentos são **fictícios**, gerados por software.

## 🙏 Créditos — obrigado aos autores das assinaturas

Este trabalho só foi possível graças a quem coletou e disponibilizou publicamente as assinaturas. Todo o crédito pelas assinaturas-fonte é de:

- **[divyanshrai](https://www.kaggle.com/divyanshrai)** — dataset [Handwritten Signatures](https://www.kaggle.com/datasets/divyanshrai/handwritten-signatures) *(padrão NFI)*.
- **[robinreni](https://www.kaggle.com/robinreni)** — dataset [Signature Verification Dataset](https://www.kaggle.com/datasets/robinreni/signature-verification-dataset) *(estilo CEDAR)*.
- **[mallapraveen](https://www.kaggle.com/mallapraveen)** — dataset [Signature Matching](https://www.kaggle.com/datasets/mallapraveen/signature-matching) *(estilo CEDAR)*.

Essas bases derivam de datasets clássicos de pesquisa em assinatura manuscrita — notavelmente o **CEDAR Signature Database** (University at Buffalo) e dados no padrão **NFI/forense** —, aos quais também sou grato.

*Gerado com um pipeline próprio em Python (Pillow + Faker + num2words): geração de documentos, extração de tinta e rotulagem.*
