# -*- coding: utf-8 -*-
"""
Conteudo juridico/documental REALISTA e multilingue para os documentos gerados.

Fornece (tudo puro-Python, sem PIL):
  - format_date_long(date, lang)   -> "17 de maio de 2024" / "May 17, 2024" / "2024年5月17日"
  - format_currency(value, lang)   -> "R$ 12.500,00" / "$12,500.00"
  - valor_extenso(value, lang)     -> "doze mil e quinhentos reais" (usa num2words; "" se indisponivel)
  - format_id(rng, fk, lang, is_company) -> (rotulo, valor)   ex: ("CPF", "508.412.736-26")
  - build_contract(rng, fk, lang, fullness) -> dict com titulo, partes, preambulo,
        clausulas (cabecalho + corpo ja preenchidos), fecho, local/data e papeis de assinatura.
  - build_receipt(rng, fk, lang) -> dict com titulo, corpo e local/data de um recibo realista.

As lacunas {..} dos modelos sao preenchidas aqui; quem renderiza recebe texto pronto.
"""

# ---------------------------------------------------------------------------
#  Datas, moeda, documentos
# ---------------------------------------------------------------------------
MONTHS = {
    "pt_BR": ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho",
              "agosto", "setembro", "outubro", "novembro", "dezembro"],
    "es_ES": ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
              "agosto", "septiembre", "octubre", "noviembre", "diciembre"],
    "fr_FR": ["janvier", "février", "mars", "avril", "mai", "juin", "juillet",
              "août", "septembre", "octobre", "novembre", "décembre"],
    "de_DE": ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli",
              "August", "September", "Oktober", "November", "Dezember"],
    "en_US": ["January", "February", "March", "April", "May", "June", "July",
              "August", "September", "October", "November", "December"],
}


def format_date_long(d, lang):
    try:
        if lang == "zh_CN":
            return "%d年%d月%d日" % (d.year, d.month, d.day)
        if lang == "en_US":
            return "%s %d, %d" % (MONTHS["en_US"][d.month - 1], d.day, d.year)
        if lang == "de_DE":
            return "%d. %s %d" % (d.day, MONTHS["de_DE"][d.month - 1], d.year)
        if lang == "fr_FR":
            return "%d %s %d" % (d.day, MONTHS["fr_FR"][d.month - 1], d.year)
        months = MONTHS.get(lang, MONTHS["en_US"])  # pt_BR, es_ES
        return "%d de %s de %d" % (d.day, months[d.month - 1], d.year)
    except Exception:
        return str(d)


# (simbolo, separador_milhar, separador_decimal)
_CURRENCY = {
    "pt_BR": ("R$", ".", ","), "es_ES": ("€", ".", ","), "fr_FR": ("€", " ", ","),
    "de_DE": ("€", ".", ","), "en_US": ("$", ",", "."), "zh_CN": ("¥", ",", "."),
}


def format_currency(value, lang):
    sym, ts, ds = _CURRENCY.get(lang, ("$", ",", "."))
    s = "{:,.2f}".format(round(float(value), 2))  # estilo en: 12,500.50
    if (ts, ds) != (",", "."):
        s = s.replace(",", "\0").replace(".", ds).replace("\0", ts)
    return "%s%s" % (sym, s) if lang in ("en_US", "zh_CN") else "%s %s" % (sym, s)


def valor_extenso(value, lang):
    """Valor por extenso (usa num2words). Retorna '' se a lib nao estiver instalada."""
    try:
        from num2words import num2words
    except Exception:
        return ""
    try:
        if lang == "pt_BR":
            return num2words(round(float(value), 2), lang="pt_BR", to="currency")
        cur = {"en_US": "USD", "es_ES": "EUR", "fr_FR": "EUR", "de_DE": "EUR"}
        if lang not in cur:
            return ""
        return num2words(round(float(value), 2), lang=lang.split("_")[0],
                         to="currency", currency=cur[lang])
    except Exception:
        return ""


def format_id(rng, fk, lang, is_company=False):
    """Devolve (rotulo, numero_formatado) plausivel para o idioma."""
    try:
        if lang == "pt_BR":
            if is_company and hasattr(fk, "cnpj"):
                return ("CNPJ", fk.cnpj())
            if hasattr(fk, "cpf"):
                return ("CPF", fk.cpf())
        if lang == "en_US":
            if is_company:
                return ("EIN", "%02d-%07d" % (rng.randint(10, 99), rng.randint(0, 9999999)))
            return ("SSN", "%03d-%02d-%04d" % (rng.randint(100, 899), rng.randint(10, 99), rng.randint(1, 9999)))
        if lang == "es_ES":
            return ("CIF", "%s-%08d" % (rng.choice("ABCDEFGH"), rng.randint(0, 99999999))) if is_company \
                else ("DNI", "%08d%s" % (rng.randint(0, 99999999), rng.choice("TRWAGMYFPDXBNJZSQVHLCKE")))
        if lang == "fr_FR":
            return ("SIRET", "%014d" % rng.randint(0, 99999999999999)) if is_company \
                else ("N° INSEE", "%013d" % rng.randint(0, 9999999999999))
        if lang == "de_DE":
            return ("USt-IdNr.", "DE%09d" % rng.randint(0, 999999999)) if is_company \
                else ("Pers-Nr.", "%011d" % rng.randint(0, 99999999999))
        if lang == "zh_CN":
            return ("统一社会信用代码", "91%016d" % rng.randint(0, 9999999999999999)) if is_company \
                else ("身份证号", "%d" % rng.randint(10 ** 17, 10 ** 18 - 1))
    except Exception:
        pass
    return ("ID", str(rng.randint(10 ** 8, 10 ** 9)))


# ---------------------------------------------------------------------------
#  Numeracao das clausulas
# ---------------------------------------------------------------------------
_ORD_PT = ["PRIMEIRA", "SEGUNDA", "TERCEIRA", "QUARTA", "QUINTA", "SEXTA", "SÉTIMA",
           "OITAVA", "NONA", "DÉCIMA", "DÉCIMA PRIMEIRA", "DÉCIMA SEGUNDA",
           "DÉCIMA TERCEIRA", "DÉCIMA QUARTA", "DÉCIMA QUINTA", "DÉCIMA SEXTA"]
_ORD_ES = ["PRIMERA", "SEGUNDA", "TERCERA", "CUARTA", "QUINTA", "SEXTA", "SÉPTIMA",
           "OCTAVA", "NOVENA", "DÉCIMA", "UNDÉCIMA", "DUODÉCIMA",
           "DECIMOTERCERA", "DECIMOCUARTA", "DECIMOQUINTA", "DECIMOSEXTA"]
_ZH_NUM = ["一", "二", "三", "四", "五", "六", "七", "八", "九", "十",
           "十一", "十二", "十三", "十四", "十五", "十六"]


def clause_heading(lang, idx, topic):
    if lang == "pt_BR":
        o = _ORD_PT[idx] if idx < len(_ORD_PT) else "%dª" % (idx + 1)
        return "CLÁUSULA %s – %s" % (o, topic)
    if lang == "es_ES":
        o = _ORD_ES[idx] if idx < len(_ORD_ES) else "%dª" % (idx + 1)
        return "CLÁUSULA %s – %s" % (o, topic)
    if lang == "en_US":
        return "CLAUSE %d – %s" % (idx + 1, topic)
    if lang == "fr_FR":
        return "ARTICLE %d – %s" % (idx + 1, topic)
    if lang == "de_DE":
        return "§ %d – %s" % (idx + 1, topic)
    if lang == "zh_CN":
        o = _ZH_NUM[idx] if idx < len(_ZH_NUM) else str(idx + 1)
        return "第%s条  %s" % (o, topic)
    return "%d. %s" % (idx + 1, topic)


# ---------------------------------------------------------------------------
#  Corpus de contratos por idioma
# ---------------------------------------------------------------------------
# Cada idioma: types (titulo/objeto/papeis), preambulo, clausulas (topico+corpo),
# indices opcionais, fecho, qualificacao de pessoa/empresa e listas auxiliares.
CONTRACT = {
    "pt_BR": {
        "types": [
            {"title": "CONTRATO DE PRESTAÇÃO DE SERVIÇOS",
             "objeto": "a prestação, pelo CONTRATADO ao CONTRATANTE, dos serviços de {servico}, a serem executados conforme as especificações e o cronograma estabelecidos neste instrumento",
             "roles": ("CONTRATANTE", "CONTRATADO")},
            {"title": "CONTRATO DE LOCAÇÃO RESIDENCIAL",
             "objeto": "a locação do imóvel residencial situado à {endereco}, destinado exclusivamente à moradia do LOCATÁRIO e de sua família, no estado em que se encontra, conforme termo de vistoria anexo",
             "roles": ("LOCADOR", "LOCATÁRIO")},
            {"title": "CONTRATO DE LOCAÇÃO COMERCIAL",
             "objeto": "a locação do imóvel comercial situado à {endereco}, destinado exclusivamente ao exercício da atividade empresarial do LOCATÁRIO, vedada a alteração de finalidade sem anuência escrita do LOCADOR",
             "roles": ("LOCADOR", "LOCATÁRIO")},
            {"title": "CONTRATO DE LOCAÇÃO DE IMÓVEL",
             "objeto": "a locação do imóvel situado à {endereco}, destinado exclusivamente a {finalidade} do LOCATÁRIO, no estado em que se encontra",
             "roles": ("LOCADOR", "LOCATÁRIO")},
            {"title": "CONTRATO DE COMPRA E VENDA",
             "objeto": "a compra e venda do bem {bem}, de propriedade do VENDEDOR, que o transfere ao COMPRADOR livre e desembaraçado de quaisquer ônus",
             "roles": ("VENDEDOR", "COMPRADOR")},
            {"title": "TERMO DE CONFIDENCIALIDADE",
             "objeto": "o estabelecimento das condições de proteção das informações confidenciais reciprocamente divulgadas entre as partes",
             "roles": ("PARTE REVELADORA", "PARTE RECEPTORA")},
            {"title": "CONTRATO DE TRABALHO POR PRAZO DETERMINADO",
             "objeto": "a contratação do EMPREGADO para o exercício da função de {funcao}, sob subordinação e mediante a remuneração ajustada",
             "roles": ("EMPREGADOR", "EMPREGADO")},
        ],
        "preamble": "As partes acima qualificadas resolvem celebrar o presente {title}, que se regerá pelas cláusulas e condições a seguir e, nos casos omissos, pela legislação aplicável:",
        "clauses": [
            ("DO OBJETO", "O presente contrato tem por objeto {objeto}."),
            ("DO PRAZO E DA VIGÊNCIA", "O presente contrato vigorará pelo prazo de {prazo}, com início na data de sua assinatura, podendo ser prorrogado mediante termo aditivo firmado por ambas as partes."),
            ("DO VALOR E DAS CONDIÇÕES DE PAGAMENTO", "O valor total ajustado é de {valor} ({valor_ext}), a ser pago {forma_pgto}, mediante a devida quitação. O atraso no pagamento acarretará juros de mora de 1% (um por cento) ao mês, multa moratória de 2% (dois por cento) e correção monetária."),
            ("DAS OBRIGAÇÕES DAS PARTES", "Obriga-se o {parte_b} a cumprir o objeto com zelo, diligência e dentro dos prazos pactuados, respondendo por sua qualidade; e o {parte_a}, a efetuar os pagamentos nas datas avençadas e a prestar as informações necessárias à execução."),
            ("DA RESCISÃO", "O presente contrato poderá ser rescindido por qualquer das partes, imotivadamente, mediante notificação prévia e por escrito com antecedência de {dias} dias. A parte que der causa à rescisão injustificada incorrerá em multa equivalente a {multa}."),
            ("DO REAJUSTE", "Os valores previstos neste instrumento serão reajustados anualmente pela variação acumulada do {indice}, ou por outro índice que legalmente vier a substituí-lo, sempre pela menor periodicidade permitida em lei."),
            ("DA GARANTIA", "Para assegurar o fiel cumprimento das obrigações ora assumidas, o {parte_b} prestará garantia na modalidade de {garantia}, que permanecerá vigente e renovada durante todo o prazo contratual e eventuais prorrogações."),
            ("DAS PENALIDADES", "O descumprimento de qualquer cláusula sujeitará a parte infratora à multa de {multa}, sem prejuízo da apuração de perdas e danos, da execução específica da obrigação e da incidência dos demais consectários legais."),
            ("DA CONFIDENCIALIDADE", "As partes obrigam-se a manter o mais absoluto sigilo sobre todas as informações confidenciais a que tiverem acesso em razão deste contrato, ainda que após o seu término, sob pena de responderem por perdas e danos."),
            ("DA CESSÃO E TRANSFERÊNCIA", "É vedada a cessão ou transferência, total ou parcial, dos direitos e obrigações decorrentes deste contrato sem a prévia e expressa anuência, por escrito, da outra parte, sob pena de nulidade."),
            ("DA PROTEÇÃO DE DADOS", "As partes tratarão os dados pessoais a que tiverem acesso em estrita observância à Lei nº 13.709/2018 (LGPD), adotando as medidas técnicas e administrativas de segurança aptas a protegê-los de acessos não autorizados."),
            ("DO CASO FORTUITO E DA FORÇA MAIOR", "Nenhuma das partes responderá pelo inadimplemento de obrigações decorrente de caso fortuito ou de força maior, devidamente comprovados, na forma do art. 393 do Código Civil."),
            ("DAS COMUNICAÇÕES", "Todas as comunicações entre as partes deverão ser feitas por escrito e encaminhadas aos endereços indicados no preâmbulo, reputando-se recebidas na data da respectiva entrega ou confirmação eletrônica."),
            ("DAS DISPOSIÇÕES GERAIS", "A eventual tolerância de qualquer das partes quanto ao descumprimento das obrigações não implicará novação ou renúncia de direitos. As alterações deste instrumento somente serão válidas se formalizadas por escrito e assinadas pelas partes."),
            ("DO FORO", "Fica eleito o foro da comarca de {cidade}, com renúncia expressa a qualquer outro, por mais privilegiado que seja, para dirimir as questões oriundas do presente contrato."),
        ],
        "para_label": "Parágrafo único.",
        "subnote": ["A presente disposição obriga as partes, seus herdeiros e sucessores a qualquer título.",
                    "O descumprimento desta cláusula constitui infração contratual de natureza grave.",
                    "Os prazos aqui previstos contam-se em dias corridos, salvo disposição expressa em contrário.",
                    "Eventuais despesas dela decorrentes correrão por conta da parte que lhes der causa."],
        "indice": ["IPCA/IBGE", "IGP-M/FGV", "INPC/IBGE"],
        "garantia": ["caução em dinheiro equivalente a 3 (três) meses de aluguel", "fiança",
                     "seguro-fiança", "cessão fiduciária de quotas de fundo de investimento"],
        "closing": "E, por estarem assim justas e contratadas, as partes firmam o presente instrumento em 02 (duas) vias de igual teor e forma, na presença das testemunhas abaixo, para que produza seus jurídicos e legais efeitos.",
        "qualif_pessoa": "{nome}, {nac}, {civil}, {prof}, portador(a) da Cédula de Identidade RG nº {rg} e inscrito(a) no CPF sob o nº {id}, residente e domiciliado(a) à {end}",
        "qualif_empresa": "{nome}, pessoa jurídica de direito privado, inscrita no CNPJ sob o nº {id}, com sede à {end}, neste ato representada na forma de seu contrato social",
        "nac": ["brasileiro(a)"],
        "civil": ["solteiro(a)", "casado(a)", "divorciado(a)", "viúvo(a)", "em união estável"],
        "servico": ["consultoria empresarial", "manutenção predial", "desenvolvimento de software",
                    "assessoria contábil", "treinamento corporativo", "limpeza e conservação",
                    "vigilância patrimonial", "transporte de cargas", "marketing digital"],
        "bem": ["veículo automotor marca/modelo a seguir descrito", "imóvel urbano objeto da matrícula indicada",
                "maquinário industrial relacionado em anexo", "mobiliário e equipamentos de escritório"],
        "finalidade": ["fins residenciais", "fins comerciais", "instalação de escritório"],
        "funcao": ["Analista Administrativo", "Auxiliar de Produção", "Consultor Técnico",
                   "Assistente de Vendas", "Operador de Logística"],
        "prazo": ["12 (doze) meses", "24 (vinte e quatro) meses", "6 (seis) meses",
                  "prazo indeterminado", "30 (trinta) meses"],
        "forma_pgto": ["em parcela única, em até 10 (dez) dias úteis após a assinatura",
                       "em {n} parcelas mensais, iguais e sucessivas, vencendo-se a primeira em 30 dias",
                       "mediante depósito em conta corrente de titularidade do credor, até o 5º dia útil de cada mês",
                       "sendo 30% (trinta por cento) na assinatura e o saldo na conclusão do objeto"],
        "dias": ["30 (trinta)", "60 (sessenta)", "90 (noventa)"],
        "multa": ["20% (vinte por cento) sobre o valor total do contrato",
                  "10% (dez por cento) sobre o saldo remanescente",
                  "3 (três) vezes o valor da parcela mensal"],
        "and": "e",
    },
    "en_US": {
        "types": [
            {"title": "SERVICES AGREEMENT",
             "objeto": "the provision by the CONTRACTOR to the CLIENT of {servico} services, to be performed in accordance with the specifications and schedule set forth herein",
             "roles": ("CLIENT", "CONTRACTOR")},
            {"title": "RESIDENTIAL LEASE AGREEMENT",
             "objeto": "the lease of the property located at {endereco}, to be used solely for {finalidade} by the TENANT",
             "roles": ("LANDLORD", "TENANT")},
            {"title": "SALE AND PURCHASE AGREEMENT",
             "objeto": "the sale and purchase of {bem}, owned by the SELLER, free and clear of any liens or encumbrances",
             "roles": ("SELLER", "BUYER")},
            {"title": "NON-DISCLOSURE AGREEMENT",
             "objeto": "the protection of the confidential information mutually disclosed by the parties",
             "roles": ("DISCLOSING PARTY", "RECEIVING PARTY")},
            {"title": "FIXED-TERM EMPLOYMENT CONTRACT",
             "objeto": "the engagement of the EMPLOYEE to perform the role of {funcao}, under subordination and for the agreed compensation",
             "roles": ("EMPLOYER", "EMPLOYEE")},
        ],
        "preamble": "The parties identified above agree to enter into this {title}, which shall be governed by the following terms and conditions and, where silent, by applicable law:",
        "clauses": [
            ("PURPOSE", "The purpose of this agreement is {objeto}."),
            ("TERM", "This agreement shall remain in force for a period of {prazo}, commencing on the date of its execution, and may be renewed by a written amendment signed by both parties."),
            ("PRICE AND PAYMENT", "The total agreed amount is {valor} ({valor_ext}), payable {forma_pgto}, against due receipt. Late payment shall accrue default interest of 1% (one percent) per month, a 2% (two percent) penalty and monetary adjustment."),
            ("OBLIGATIONS OF THE PARTIES", "The {parte_b} shall perform the subject matter with diligence and within the agreed deadlines, being liable for its quality; and the {parte_a} shall make payments on the agreed dates and provide the information required for performance."),
            ("TERMINATION", "This agreement may be terminated by either party, without cause, upon {dias} days' prior written notice. The party causing wrongful termination shall pay a penalty equal to {multa}."),
            ("PRICE ADJUSTMENT", "The amounts set forth herein shall be adjusted annually by the accumulated variation of {indice}, or by any index that may lawfully replace it."),
            ("SECURITY", "To secure the faithful performance of the obligations herein, the {parte_b} shall provide security in the form of {garantia}, which shall remain in force throughout the contractual term and any renewals."),
            ("PENALTIES", "Breach of any clause shall subject the defaulting party to a penalty of {multa}, without prejudice to the assessment of damages and to specific performance of the obligation."),
            ("CONFIDENTIALITY", "The parties shall keep strictly confidential all information accessed by reason of this agreement, even after its termination, under penalty of liability for damages."),
            ("ASSIGNMENT", "Neither party may assign or transfer, in whole or in part, the rights and obligations under this agreement without the prior express written consent of the other party."),
            ("DATA PROTECTION", "The parties shall process any personal data accessed hereunder in strict compliance with applicable data protection laws, adopting appropriate technical and organizational security measures."),
            ("FORCE MAJEURE", "Neither party shall be liable for non-performance caused by a duly evidenced event of force majeure or fortuitous event beyond its reasonable control."),
            ("NOTICES", "All notices shall be made in writing and sent to the addresses stated in the preamble, being deemed received on the date of their delivery or electronic confirmation."),
            ("GENERAL PROVISIONS", "Any forbearance by either party regarding a breach shall not constitute novation or waiver of rights. Amendments to this instrument shall be valid only if made in writing and signed by the parties."),
            ("GOVERNING LAW AND JURISDICTION", "The parties elect the courts of {cidade} to settle any disputes arising from this agreement, expressly waiving any other."),
        ],
        "para_label": "Sole paragraph.",
        "subnote": ["This provision shall bind the parties, their heirs and successors on any account.",
                    "Breach of this clause shall constitute a material contractual default.",
                    "The periods set forth herein shall be counted in calendar days unless otherwise stated.",
                    "Any resulting expenses shall be borne by the party that gives rise to them."],
        "indice": ["the Consumer Price Index (CPI)", "the producer price index"],
        "garantia": ["a security deposit equal to three (3) months", "a surety bond", "a bank guarantee"],
        "closing": "IN WITNESS WHEREOF, the parties execute this instrument in two (02) counterparts of equal content and form, in the presence of the witnesses below, for all legal purposes.",
        "qualif_pessoa": "{nome}, {nac}, {civil}, {prof}, holder of ID No. {rg} and registered under {idlabel} No. {id}, residing at {end}",
        "qualif_empresa": "{nome}, a legal entity registered under {idlabel} No. {id}, with its registered office at {end}, herein represented in accordance with its articles of incorporation",
        "nac": ["U.S. citizen"],
        "civil": ["single", "married", "divorced", "widowed"],
        "servico": ["consulting", "facility maintenance", "software development", "accounting advisory",
                    "corporate training", "cleaning", "security", "freight transport", "digital marketing"],
        "bem": ["the motor vehicle described below", "the urban property under the referenced title",
                "the industrial machinery listed in the annex", "the office furniture and equipment"],
        "finalidade": ["residential purposes", "commercial purposes", "office use"],
        "funcao": ["Administrative Analyst", "Production Assistant", "Technical Consultant",
                   "Sales Associate", "Logistics Operator"],
        "prazo": ["twelve (12) months", "twenty-four (24) months", "six (6) months", "an indefinite term"],
        "forma_pgto": ["in a single installment, within ten (10) business days of execution",
                       "in {n} equal monthly installments, the first due in 30 days",
                       "by bank transfer to the creditor's account by the 5th business day of each month",
                       "30% upon execution and the balance upon completion"],
        "dias": ["thirty (30)", "sixty (60)", "ninety (90)"],
        "multa": ["20% (twenty percent) of the total contract value",
                  "10% (ten percent) of the outstanding balance",
                  "three times the monthly installment"],
        "and": "and",
    },
}

# Idiomas adicionais com um conjunto solido de clausulas (reutilizam a mesma estrutura).
CONTRACT["es_ES"] = {
    "types": [
        {"title": "CONTRATO DE PRESTACIÓN DE SERVICIOS",
         "objeto": "la prestación, por el CONTRATISTA al CLIENTE, de los servicios de {servico}, conforme a las especificaciones y el cronograma establecidos en este instrumento",
         "roles": ("CLIENTE", "CONTRATISTA")},
        {"title": "CONTRATO DE ARRENDAMIENTO",
         "objeto": "el arrendamiento del inmueble sito en {endereco}, destinado exclusivamente a {finalidade} del ARRENDATARIO",
         "roles": ("ARRENDADOR", "ARRENDATARIO")},
        {"title": "CONTRATO DE COMPRAVENTA",
         "objeto": "la compraventa de {bem}, propiedad del VENDEDOR, libre de toda carga o gravamen",
         "roles": ("VENDEDOR", "COMPRADOR")},
        {"title": "ACUERDO DE CONFIDENCIALIDAD",
         "objeto": "la protección de la información confidencial mutuamente divulgada por las partes",
         "roles": ("PARTE REVELADORA", "PARTE RECEPTORA")},
    ],
    "preamble": "Las partes arriba identificadas acuerdan celebrar el presente {title}, que se regirá por las cláusulas y condiciones siguientes y, en lo no previsto, por la legislación aplicable:",
    "clauses": [
        ("DEL OBJETO", "El presente contrato tiene por objeto {objeto}."),
        ("DEL PLAZO", "El presente contrato tendrá una vigencia de {prazo}, a contar desde la fecha de su firma, pudiendo prorrogarse mediante anexo escrito firmado por ambas partes."),
        ("DEL PRECIO Y FORMA DE PAGO", "El importe total acordado es de {valor} ({valor_ext}), pagadero {forma_pgto}, contra el correspondiente recibo."),
        ("DE LAS OBLIGACIONES", "El {parte_b} se obliga a ejecutar el objeto con diligencia y dentro de los plazos pactados; y el {parte_a}, a efectuar los pagos en las fechas acordadas."),
        ("DE LA CONFIDENCIALIDAD", "Las partes se obligan a mantener en secreto toda la información confidencial a la que accedan con motivo de este contrato, aun después de su término."),
        ("DE LA RESOLUCIÓN", "El presente contrato podrá resolverse por cualquiera de las partes, sin causa, mediante preaviso por escrito de {dias} días. La parte que cause la resolución injustificada pagará una penalización de {multa}."),
        ("DE LAS DISPOSICIONES GENERALES", "La tolerancia de cualquiera de las partes ante un incumplimiento no implicará novación ni renuncia de derechos. Toda modificación deberá constar por escrito."),
        ("DE LAS PENALIDADES", "El incumplimiento de cualquier cláusula obligará a la parte infractora a una penalización de {multa}, sin perjuicio de los daños y perjuicios y de la ejecución específica de la obligación."),
        ("DE LAS COMUNICACIONES", "Todas las comunicaciones se harán por escrito y se remitirán a los domicilios indicados en el encabezamiento, teniéndose por recibidas en la fecha de su entrega."),
        ("DE LA PROTECCIÓN DE DATOS", "Las partes tratarán los datos personales a los que accedan conforme a la normativa de protección de datos aplicable, adoptando las medidas de seguridad oportunas."),
        ("DE LA JURISDICCIÓN", "Las partes se someten a los juzgados y tribunales de {cidade}, con renuncia a cualquier otro fuero que pudiera corresponderles."),
    ],
    "para_label": "Párrafo único.",
    "subnote": ["Esta disposición obliga a las partes, sus herederos y sucesores a cualquier título.",
                "El incumplimiento de esta cláusula constituye una infracción contractual grave.",
                "Los plazos aquí previstos se cuentan en días naturales, salvo indicación en contrario."],
    "closing": "Y en prueba de conformidad, las partes firman el presente documento en dos (02) ejemplares de igual tenor, en presencia de los testigos abajo firmantes.",
    "qualif_pessoa": "{nome}, {nac}, {civil}, {prof}, con documento {idlabel} nº {id}, con domicilio en {end}",
    "qualif_empresa": "{nome}, entidad inscrita con {idlabel} nº {id}, con domicilio social en {end}, representada conforme a sus estatutos",
    "nac": ["de nacionalidad española"], "civil": ["soltero/a", "casado/a", "divorciado/a", "viudo/a"],
    "servico": ["consultoría", "mantenimiento", "desarrollo de software", "asesoría contable", "formación"],
    "bem": ["el vehículo descrito a continuación", "el inmueble objeto de la referencia", "la maquinaria del anexo"],
    "finalidade": ["uso residencial", "uso comercial"], "funcao": ["Analista", "Técnico", "Comercial"],
    "prazo": ["12 (doce) meses", "24 (veinticuatro) meses", "6 (seis) meses", "duración indefinida"],
    "forma_pgto": ["en un único pago, en 10 días hábiles", "en {n} cuotas mensuales", "mediante transferencia bancaria"],
    "dias": ["30 (treinta)", "60 (sesenta)"], "multa": ["el 20% del valor total", "el 10% del saldo pendiente"],
    "and": "y",
}

CONTRACT["fr_FR"] = {
    "types": [
        {"title": "CONTRAT DE PRESTATION DE SERVICES",
         "objeto": "la fourniture, par le PRESTATAIRE au CLIENT, des services de {servico}, exécutés conformément aux spécifications et au calendrier prévus aux présentes",
         "roles": ("CLIENT", "PRESTATAIRE")},
        {"title": "CONTRAT DE BAIL D'HABITATION",
         "objeto": "la location du bien situé au {endereco}, destiné exclusivement à {finalidade} du PRENEUR",
         "roles": ("BAILLEUR", "PRENEUR")},
        {"title": "CONTRAT DE VENTE",
         "objeto": "la vente de {bem}, propriété du VENDEUR, libre de toute charge ou hypothèque",
         "roles": ("VENDEUR", "ACHETEUR")},
        {"title": "ACCORD DE CONFIDENTIALITÉ",
         "objeto": "la protection des informations confidentielles mutuellement communiquées par les parties",
         "roles": ("PARTIE DIVULGATRICE", "PARTIE RÉCEPTRICE")},
    ],
    "preamble": "Les parties identifiées ci-dessus conviennent de conclure le présent {title}, régi par les clauses et conditions suivantes et, à défaut, par la législation applicable :",
    "clauses": [
        ("OBJET", "Le présent contrat a pour objet {objeto}."),
        ("DURÉE", "Le présent contrat est conclu pour une durée de {prazo}, à compter de sa signature, renouvelable par avenant écrit signé des deux parties."),
        ("PRIX ET PAIEMENT", "Le montant total convenu est de {valor} ({valor_ext}), payable {forma_pgto}, contre quittance."),
        ("OBLIGATIONS DES PARTIES", "Le {parte_b} s'engage à exécuter l'objet avec diligence et dans les délais convenus ; et le {parte_a}, à effectuer les paiements aux dates convenues."),
        ("CONFIDENTIALITÉ", "Les parties s'engagent à garder confidentielles toutes les informations auxquelles elles accèdent du fait du présent contrat, même après son terme."),
        ("RÉSILIATION", "Le présent contrat peut être résilié par l'une ou l'autre partie, sans motif, moyennant un préavis écrit de {dias} jours. La partie à l'origine d'une résiliation injustifiée paiera une pénalité de {multa}."),
        ("DISPOSITIONS GÉNÉRALES", "La tolérance d'une partie face à un manquement n'emporte ni novation ni renonciation. Toute modification doit être faite par écrit."),
        ("PÉNALITÉS", "Tout manquement à une clause expose la partie défaillante à une pénalité de {multa}, sans préjudice des dommages-intérêts et de l'exécution forcée de l'obligation."),
        ("NOTIFICATIONS", "Toutes les communications sont faites par écrit et adressées aux adresses indiquées au préambule, réputées reçues à la date de leur remise."),
        ("PROTECTION DES DONNÉES", "Les parties traitent les données personnelles auxquelles elles accèdent conformément à la réglementation applicable, en adoptant les mesures de sécurité appropriées."),
        ("COMPÉTENCE", "Les parties attribuent compétence aux tribunaux de {cidade} pour tout litige né du présent contrat, avec renonciation à tout autre for."),
    ],
    "para_label": "Paragraphe unique.",
    "subnote": ["Cette disposition lie les parties, leurs héritiers et ayants cause à tout titre.",
                "Tout manquement à la présente clause constitue une faute contractuelle grave.",
                "Les délais prévus se comptent en jours calendaires, sauf indication contraire."],
    "closing": "En foi de quoi, les parties signent le présent acte en deux (02) exemplaires de même teneur, en présence des témoins soussignés.",
    "qualif_pessoa": "{nome}, {nac}, {civil}, {prof}, titulaire du {idlabel} n° {id}, demeurant au {end}",
    "qualif_empresa": "{nome}, personne morale immatriculée sous le {idlabel} n° {id}, dont le siège est au {end}, représentée conformément à ses statuts",
    "nac": ["de nationalité française"], "civil": ["célibataire", "marié(e)", "divorcé(e)", "veuf/veuve"],
    "servico": ["conseil", "maintenance", "développement logiciel", "comptabilité", "formation"],
    "bem": ["le véhicule décrit ci-après", "le bien immobilier référencé", "le matériel listé en annexe"],
    "finalidade": ["usage d'habitation", "usage commercial"], "funcao": ["Analyste", "Technicien", "Commercial"],
    "prazo": ["12 (douze) mois", "24 (vingt-quatre) mois", "6 (six) mois", "durée indéterminée"],
    "forma_pgto": ["en un seul versement, sous 10 jours ouvrés", "en {n} mensualités", "par virement bancaire"],
    "dias": ["30 (trente)", "60 (soixante)"], "multa": ["20% du montant total", "10% du solde restant"],
    "and": "et",
}

CONTRACT["de_DE"] = {
    "types": [
        {"title": "DIENSTLEISTUNGSVERTRAG",
         "objeto": "die Erbringung der Leistungen {servico} durch den AUFTRAGNEHMER für den AUFTRAGGEBER nach Maßgabe der hierin festgelegten Spezifikationen",
         "roles": ("AUFTRAGGEBER", "AUFTRAGNEHMER")},
        {"title": "MIETVERTRAG",
         "objeto": "die Vermietung der Immobilie in {endereco}, ausschließlich zur Nutzung als {finalidade} durch den MIETER",
         "roles": ("VERMIETER", "MIETER")},
        {"title": "KAUFVERTRAG",
         "objeto": "den Kauf von {bem}, Eigentum des VERKÄUFERS, frei von Lasten und Rechten Dritter",
         "roles": ("VERKÄUFER", "KÄUFER")},
        {"title": "GEHEIMHALTUNGSVEREINBARUNG",
         "objeto": "den Schutz der zwischen den Parteien ausgetauschten vertraulichen Informationen",
         "roles": ("OFFENLEGENDE PARTEI", "EMPFANGENDE PARTEI")},
    ],
    "preamble": "Die vorstehend genannten Parteien schließen den vorliegenden {title}, der sich nach den folgenden Bestimmungen und im Übrigen nach geltendem Recht richtet:",
    "clauses": [
        ("GEGENSTAND", "Gegenstand dieses Vertrages ist {objeto}."),
        ("LAUFZEIT", "Dieser Vertrag wird für die Dauer von {prazo} ab Unterzeichnung geschlossen und kann durch schriftlichen Nachtrag verlängert werden."),
        ("VERGÜTUNG UND ZAHLUNG", "Der Gesamtbetrag beträgt {valor} ({valor_ext}), zahlbar {forma_pgto}, gegen Quittung."),
        ("PFLICHTEN DER PARTEIEN", "Der {parte_b} verpflichtet sich, den Gegenstand sorgfältig und fristgerecht zu erfüllen; der {parte_a}, die Zahlungen termingerecht zu leisten."),
        ("VERTRAULICHKEIT", "Die Parteien verpflichten sich, alle im Rahmen dieses Vertrages erlangten vertraulichen Informationen auch nach Vertragsende geheim zu halten."),
        ("KÜNDIGUNG", "Dieser Vertrag kann von beiden Parteien ohne Angabe von Gründen mit einer Frist von {dias} Tagen schriftlich gekündigt werden. Bei unbegründeter Kündigung ist eine Vertragsstrafe von {multa} zu zahlen."),
        ("ALLGEMEINE BESTIMMUNGEN", "Eine Duldung von Pflichtverletzungen begründet weder Novation noch Verzicht. Änderungen bedürfen der Schriftform."),
        ("VERTRAGSSTRAFEN", "Bei Verletzung einer Bestimmung schuldet die verletzende Partei eine Vertragsstrafe von {multa}, unbeschadet des Schadensersatzes und der Erfüllung der Verpflichtung."),
        ("MITTEILUNGEN", "Alle Mitteilungen erfolgen schriftlich an die im Rubrum genannten Anschriften und gelten am Tag ihrer Zustellung als zugegangen."),
        ("DATENSCHUTZ", "Die Parteien verarbeiten personenbezogene Daten, auf die sie zugreifen, im Einklang mit den geltenden Datenschutzvorschriften und treffen geeignete Sicherheitsmaßnahmen."),
        ("GERICHTSSTAND", "Gerichtsstand für alle Streitigkeiten aus diesem Vertrag ist {cidade}."),
    ],
    "para_label": "Einziger Absatz.",
    "subnote": ["Diese Bestimmung bindet die Parteien, ihre Erben und Rechtsnachfolger.",
                "Ein Verstoß gegen diese Klausel stellt eine schwerwiegende Vertragsverletzung dar.",
                "Die genannten Fristen werden in Kalendertagen gerechnet, sofern nichts anderes bestimmt ist."],
    "closing": "Zur Bestätigung unterzeichnen die Parteien diese Urkunde in zwei (02) gleichlautenden Ausfertigungen in Gegenwart der unten genannten Zeugen.",
    "qualif_pessoa": "{nome}, {nac}, {civil}, {prof}, {idlabel} {id}, wohnhaft in {end}",
    "qualif_empresa": "{nome}, juristische Person, eingetragen unter {idlabel} {id}, mit Sitz in {end}, vertreten gemäß ihrer Satzung",
    "nac": ["deutsche(r) Staatsangehörige(r)"], "civil": ["ledig", "verheiratet", "geschieden", "verwitwet"],
    "servico": ["Beratung", "Wartung", "Softwareentwicklung", "Buchhaltung", "Schulung"],
    "bem": ["das nachstehend beschriebene Fahrzeug", "die bezeichnete Immobilie", "die in der Anlage aufgeführten Maschinen"],
    "finalidade": ["Wohnzwecke", "Gewerbezwecke"], "funcao": ["Sachbearbeiter", "Techniker", "Vertrieb"],
    "prazo": ["12 (zwölf) Monate", "24 (vierundzwanzig) Monate", "6 (sechs) Monate", "unbestimmte Dauer"],
    "forma_pgto": ["in einer Zahlung binnen 10 Werktagen", "in {n} Monatsraten", "per Banküberweisung"],
    "dias": ["30 (dreißig)", "60 (sechzig)"], "multa": ["20% des Gesamtwerts", "10% des Restbetrags"],
    "and": "und",
}

CONTRACT["zh_CN"] = {
    "types": [
        {"title": "服务合同",
         "objeto": "由乙方向甲方提供{servico}服务，并按照本合同约定的标准与进度履行",
         "roles": ("甲方", "乙方")},
        {"title": "房屋租赁合同",
         "objeto": "位于{endereco}的房屋之租赁，仅供承租方用于{finalidade}",
         "roles": ("出租方", "承租方")},
        {"title": "买卖合同",
         "objeto": "出卖方所有的{bem}之买卖，标的物不存在任何权利负担",
         "roles": ("出卖方", "买受方")},
        {"title": "保密协议",
         "objeto": "对双方相互披露之保密信息予以保护",
         "roles": ("披露方", "接收方")},
    ],
    "preamble": "上述双方经友好协商，就有关事宜订立本{title}，并约定如下条款，未尽事宜依照相关法律执行：",
    "clauses": [
        ("标的", "本合同标的为{objeto}。"),
        ("期限", "本合同期限为{prazo}，自签署之日起算，经双方书面同意可以续期。"),
        ("价款与支付", "合同总金额为{valor}（{valor_ext}），{forma_pgto}，并出具相应凭证。"),
        ("双方义务", "乙方应勤勉履行标的并保证质量；甲方应按约定日期付款并提供必要资料。"),
        ("保密条款", "双方应对因本合同知悉之保密信息予以保密，合同终止后亦然，违者应赔偿损失。"),
        ("解除", "任何一方可提前{dias}日书面通知无理由解除本合同。无正当理由解除的一方应支付{multa}之违约金。"),
        ("一般条款", "一方对违约行为的容忍不构成债之更新或权利放弃。本合同之变更须以书面形式作出。"),
        ("违约责任", "一方违反任何条款的，应向对方支付{multa}之违约金，并不影响对方就损失另行索赔及要求继续履行。"),
        ("通知", "双方之间的一切通知均应以书面形式作出，并送达本合同首部所载地址，于送达之日视为送达。"),
        ("数据保护", "双方应按照适用的数据保护法律处理因本合同知悉的个人信息，并采取适当的安全措施。"),
        ("管辖", "因本合同发生之争议，双方约定由{cidade}有管辖权之法院管辖。"),
    ],
    "para_label": "",
    "subnote": ["本条款对双方及其继承人、受让人均具约束力。", "违反本条款构成严重违约。",
                "本合同所定期限除另有约定外，按日历日计算。"],
    "closing": "本合同一式两份，双方各执一份，具有同等法律效力，并在下列见证人在场的情况下签署。",
    "qualif_pessoa": "{nome}，{civil}，{prof}，{idlabel}：{id}，住所地：{end}",
    "qualif_empresa": "{nome}，依法设立之法人，{idlabel}：{id}，住所地：{end}，由其法定代表人代表",
    "nac": ["中国公民"], "civil": ["未婚", "已婚", "离异"], "servico": ["咨询", "维护", "软件开发", "财务", "培训"],
    "bem": ["下列车辆", "所述房产", "附件所列设备"], "finalidade": ["居住", "经营"],
    "funcao": ["行政专员", "技术顾问", "销售代表"],
    "prazo": ["12个月", "24个月", "6个月", "不定期"],
    "forma_pgto": ["于签署后10个工作日内一次性支付", "分{n}期按月支付", "通过银行转账支付"],
    "dias": ["30", "60"], "multa": ["合同总额的20%", "剩余金额的10%"], "and": "、",
}


def _fill(template, **kw):
    try:
        return template.format(**kw)
    except Exception:
        return template


def build_contract(rng, fk, lang, fullness=0.6):
    """Monta um contrato REALISTA. Retorna dict com texto ja preenchido."""
    C = CONTRACT.get(lang, CONTRACT["en_US"])
    ctype = rng.choice(C["types"])
    role_a, role_b = ctype["roles"]

    # valores aleatorios coerentes
    value = round(rng.uniform(1500, 480000), 2)
    n_parc = rng.choice([3, 6, 10, 12])
    cidade = fk.city() if hasattr(fk, "city") else "—"
    forma = rng.choice(C["forma_pgto"]).replace("{n}", str(n_parc))

    objeto = _fill(ctype["objeto"],
                   servico=rng.choice(C.get("servico", ["—"])),
                   endereco=(fk.address().replace("\n", ", ") if hasattr(fk, "address") else "—"),
                   bem=rng.choice(C.get("bem", ["—"])),
                   finalidade=rng.choice(C.get("finalidade", ["—"])),
                   funcao=rng.choice(C.get("funcao", ["—"])))

    subs = dict(objeto=objeto, prazo=rng.choice(C["prazo"]),
                valor=format_currency(value, lang), valor_ext=valor_extenso(value, lang),
                forma_pgto=forma, parte_a=role_a, parte_b=role_b,
                dias=rng.choice(C["dias"]), multa=rng.choice(C["multa"]), cidade=cidade,
                indice=rng.choice(C.get("indice", ["—"])),
                garantia=rng.choice(C.get("garantia", ["—"])))

    # Numero de clausulas conforme a densidade: prefixo na ordem logica + FORO ao final.
    # Quanto mais "cheio" o contrato, mais clausulas entram (ate todas).
    pool = C["clauses"]
    n_total = len(pool)
    k = int(round(4 + fullness * (n_total - 1 - 4)))
    k = max(4, min(k, n_total - 1))
    idxs = sorted(set(list(range(k)) + [n_total - 1]))
    dense = fullness > 0.85
    para_label = C.get("para_label", "")
    subnotes = C.get("subnote", [])
    clauses = []
    for n, i in enumerate(idxs):
        topic, body = pool[i]
        filled = _fill(body, **subs).replace(" ()", "").replace("（）", "").replace("()", "")
        # contratos muito densos ganham sub-paragrafos (paragrafo unico / §)
        if dense and subnotes and i != n_total - 1 and rng.random() < 0.45:
            extra = rng.choice(subnotes)
            filled = filled + " " + ((para_label + " ") if para_label else "") + extra
        clauses.append((clause_heading(lang, n, topic), filled))

    # qualificacao das partes
    def qualif(is_company):
        nome = fk.company() if (is_company and hasattr(fk, "company")) else fk.name()
        end = fk.address().replace("\n", ", ") if hasattr(fk, "address") else "—"
        idlabel, idv = format_id(rng, fk, lang, is_company)
        tmpl = C["qualif_empresa"] if is_company else C["qualif_pessoa"]
        rg_label, rg_val = format_id(rng, fk, lang, False)
        return _fill(tmpl, nome=nome, nac=rng.choice(C.get("nac", ["—"])),
                     civil=rng.choice(C.get("civil", ["—"])),
                     prof=(fk.job() if hasattr(fk, "job") else "—"),
                     idlabel=idlabel, id=idv, rg=rg_val, end=end)

    b_is_company = rng.random() < 0.5
    parties = [(role_a, qualif(False)), (role_b, qualif(b_is_company))]

    d = fk.date_object() if hasattr(fk, "date_object") else None
    place_date = "%s, %s" % (cidade, format_date_long(d, lang)) if d else cidade

    sign_roles = [role_a, role_b]
    # testemunhas em contratos mais cheios
    if fullness > 0.5:
        w = {"pt_BR": "TESTEMUNHA", "en_US": "WITNESS", "es_ES": "TESTIGO",
             "fr_FR": "TÉMOIN", "de_DE": "ZEUGE", "zh_CN": "见证人"}.get(lang, "WITNESS")
        sign_roles.append(w)

    return {"title": ctype["title"], "parties": parties, "preamble": _fill(C["preamble"], title=ctype["title"]),
            "clauses": clauses, "closing": C["closing"], "place_date": place_date, "sign_roles": sign_roles}


def build_receipt(rng, fk, lang):
    """Texto de um recibo realista (valor formatado + por extenso + data longa)."""
    value = round(rng.uniform(50, 18000), 2)
    cidade = fk.city() if hasattr(fk, "city") else "—"
    d = fk.date_object() if hasattr(fk, "date_object") else None
    data = format_date_long(d, lang) if d else "—"
    val = format_currency(value, lang)
    ext = valor_extenso(value, lang)
    pagador = fk.name()
    motivo = {
        "pt_BR": rng.choice(["prestação de serviços", "pagamento de aluguel", "venda de mercadorias",
                             "honorários profissionais", "reembolso de despesas"]),
        "en_US": rng.choice(["services rendered", "rent payment", "sale of goods",
                             "professional fees", "expense reimbursement"]),
        "es_ES": rng.choice(["prestación de servicios", "pago de alquiler", "venta de mercancías"]),
        "fr_FR": rng.choice(["prestation de services", "paiement de loyer", "vente de marchandises"]),
        "de_DE": rng.choice(["erbrachte Leistungen", "Mietzahlung", "Warenverkauf"]),
        "zh_CN": rng.choice(["提供服务", "支付租金", "销售货物"]),
    }.get(lang, "services rendered")

    templates = {
        "pt_BR": "Recebi(emos) de {p} a importância de {v}{ext}, referente a {m}. Para clareza e como prova de quitação, firmo(amos) o presente recibo.",
        "en_US": "Received from {p} the amount of {v}{ext}, for {m}. In witness whereof, I/we issue this receipt as proof of payment.",
        "es_ES": "Recibí de {p} la cantidad de {v}{ext}, en concepto de {m}. Para constancia, firmo el presente recibo.",
        "fr_FR": "Reçu de {p} la somme de {v}{ext}, au titre de {m}. En foi de quoi, je délivre le présent reçu.",
        "de_DE": "Erhalten von {p} den Betrag von {v}{ext} für {m}. Zur Bestätigung stelle(n) ich/wir diese Quittung aus.",
        "zh_CN": "今收到 {p} 支付的款项 {v}{ext}，用于{m}。特立此据，以资证明。",
    }
    extstr = (" (%s)" % ext) if ext else ""
    body = templates.get(lang, templates["en_US"]).format(p=pagador, v=val, ext=extstr, m=motivo)
    return {"amount": val, "body": body, "place_date": "%s, %s" % (cidade, data)}


# ---------------------------------------------------------------------------
#  Cartas formais e atas de reuniao (texto realista, nao Lorem ipsum)
# ---------------------------------------------------------------------------
LETTER = {
    "pt_BR": {"ref": "Ref.: {a}",
              "assuntos": ["Proposta Comercial", "Cobrança Amigável", "Comunicado Interno",
                           "Convocação para Reunião", "Resposta a Solicitação", "Notificação de Pendência"],
              "bodies": [
                  "Em atenção ao assunto em referência, vimos por meio desta informar que a documentação solicitada foi devidamente analisada por nossa equipe técnica. Solicitamos a gentileza de confirmar o recebimento e de providenciar os ajustes necessários no prazo de {p} dias úteis, a contar do recebimento desta.",
                  "Prezados senhores, comunicamos que os serviços contratados encontram-se em fase de conclusão, conforme o cronograma previamente acordado entre as partes. Permanecemos à inteira disposição para prestar quaisquer esclarecimentos que se façam necessários.",
                  "Cumprimentando-os cordialmente, encaminhamos em anexo os documentos pertinentes ao processo em epígrafe. Reiteramos a importância do cumprimento dos prazos estabelecidos e agradecemos, desde já, a costumeira atenção dispensada a esta solicitação."]},
    "en_US": {"ref": "Re: {a}",
              "assuntos": ["Commercial Proposal", "Payment Reminder", "Internal Memo",
                           "Meeting Notice", "Reply to Request", "Notice of Outstanding Items"],
              "bodies": [
                  "With reference to the matter above, we are writing to inform you that the requested documentation has been duly reviewed by our team. We kindly ask you to confirm receipt and to provide the necessary corrections within {p} business days of this letter.",
                  "Dear Sir or Madam, we hereby inform you that the contracted services are nearing completion, in accordance with the schedule previously agreed upon by the parties. We remain at your full disposal for any clarification you may require.",
                  "We kindly enclose the documents pertaining to the matter in question. We stress the importance of meeting the established deadlines and thank you in advance for your continued attention to this request."]},
    "es_ES": {"ref": "Ref.: {a}",
              "assuntos": ["Propuesta Comercial", "Recordatorio de Pago", "Comunicado Interno", "Convocatoria de Reunión"],
              "bodies": [
                  "En atención al asunto de referencia, le informamos que la documentación solicitada ha sido debidamente revisada por nuestro equipo. Le rogamos confirme su recepción y realice los ajustes necesarios en un plazo de {p} días hábiles.",
                  "Estimados señores, les comunicamos que los servicios contratados se encuentran en fase de finalización, conforme al calendario acordado. Quedamos a su entera disposición para cualquier aclaración."]},
    "fr_FR": {"ref": "Objet : {a}",
              "assuntos": ["Proposition Commerciale", "Rappel de Paiement", "Note Interne", "Convocation à une Réunion"],
              "bodies": [
                  "Concernant l'objet en référence, nous vous informons que la documentation demandée a été dûment examinée par nos services. Nous vous prions de bien vouloir en accuser réception et d'apporter les corrections nécessaires dans un délai de {p} jours ouvrés.",
                  "Madame, Monsieur, nous vous informons que les services convenus sont en voie d'achèvement, conformément au calendrier établi. Nous restons à votre entière disposition pour tout complément d'information."]},
    "de_DE": {"ref": "Betreff: {a}",
              "assuntos": ["Angebot", "Zahlungserinnerung", "Internes Memo", "Einladung zur Besprechung"],
              "bodies": [
                  "Bezüglich des oben genannten Betreffs teilen wir Ihnen mit, dass die angeforderten Unterlagen von unserem Team geprüft wurden. Wir bitten Sie, den Eingang zu bestätigen und die erforderlichen Anpassungen innerhalb von {p} Werktagen vorzunehmen.",
                  "Sehr geehrte Damen und Herren, hiermit teilen wir Ihnen mit, dass die vereinbarten Leistungen plangemäß kurz vor dem Abschluss stehen. Für Rückfragen stehen wir Ihnen jederzeit gerne zur Verfügung."]},
    "zh_CN": {"ref": "主题：{a}",
              "assuntos": ["商务提案", "付款提醒", "内部通知", "会议通知"],
              "bodies": [
                  "关于上述事项，现告知贵方所提交的资料已经我方团队审核完毕。请贵方确认收悉，并于{p}个工作日内完成必要的修改。",
                  "尊敬的先生/女士，兹通知贵方，所约定的各项服务正按计划接近完成。如需任何说明，我方随时乐意提供。"]},
}


def build_letter_body(rng, fk, lang):
    """Carta formal realista: retorna {'ref':..., 'body':...}."""
    L = LETTER.get(lang, LETTER["en_US"])
    assunto = rng.choice(L["assuntos"])
    body = rng.choice(L["bodies"]).format(p=rng.choice(["5", "10", "15", "30"]))
    return {"ref": L["ref"].format(a=assunto), "body": body}


MINUTES = {
    "pt_BR": {"intro": "Aos {d} dias do mês de {m} de {y}, reuniram-se os membros abaixo relacionados, na sede da entidade, para deliberar sobre a pauta a seguir.",
              "items": ["Abertura dos trabalhos pelo presidente da mesa;", "Leitura e aprovação da ata anterior;",
                        "Apresentação do relatório de atividades do período;", "Deliberação sobre o orçamento proposto;",
                        "Definição do cronograma de ações;", "Assuntos gerais."],
              "delib": "Após ampla discussão, as deliberações foram aprovadas por unanimidade dos presentes. Nada mais havendo a tratar, foi encerrada a reunião, lavrando-se a presente ata, que segue assinada pelos participantes."},
    "en_US": {"intro": "On the {d} day of {m}, {y}, the members listed below met at the organization's premises to deliberate on the following agenda.",
              "items": ["Opening of the session by the chair;", "Reading and approval of the previous minutes;",
                        "Presentation of the activity report for the period;", "Deliberation on the proposed budget;",
                        "Definition of the action schedule;", "Any other business."],
              "delib": "After thorough discussion, the resolutions were approved unanimously by those present. There being no further business, the meeting was adjourned, and these minutes were drawn up and signed by the participants."},
    "es_ES": {"intro": "A los {d} días del mes de {m} de {y}, se reunieron los miembros abajo indicados, en la sede de la entidad, para deliberar sobre el siguiente orden del día.",
              "items": ["Apertura de la sesión por el presidente;", "Lectura y aprobación del acta anterior;",
                        "Presentación del informe de actividades;", "Deliberación sobre el presupuesto propuesto;", "Asuntos varios."],
              "delib": "Tras amplia discusión, los acuerdos fueron aprobados por unanimidad de los presentes. No habiendo más asuntos que tratar, se levantó la sesión, redactándose la presente acta, firmada por los participantes."},
    "fr_FR": {"intro": "Le {d} {m} {y}, les membres mentionnés ci-dessous se sont réunis au siège de l'entité afin de délibérer sur l'ordre du jour suivant.",
              "items": ["Ouverture de la séance par le président;", "Lecture et approbation du procès-verbal précédent;",
                        "Présentation du rapport d'activité;", "Délibération sur le budget proposé;", "Questions diverses."],
              "delib": "Après discussion, les résolutions ont été approuvées à l'unanimité des présents. L'ordre du jour étant épuisé, la séance a été levée et le présent procès-verbal a été dressé et signé par les participants."},
    "de_DE": {"intro": "Am {d}. {m} {y} versammelten sich die nachstehend genannten Mitglieder am Sitz der Organisation, um über die folgende Tagesordnung zu beraten.",
              "items": ["Eröffnung der Sitzung durch den Vorsitzenden;", "Verlesung und Genehmigung des vorigen Protokolls;",
                        "Vorstellung des Tätigkeitsberichts;", "Beratung über den vorgeschlagenen Haushalt;", "Verschiedenes."],
              "delib": "Nach eingehender Beratung wurden die Beschlüsse einstimmig angenommen. Da keine weiteren Punkte vorlagen, wurde die Sitzung geschlossen und das vorliegende Protokoll erstellt und von den Teilnehmern unterzeichnet."},
    "zh_CN": {"intro": "{y}年{m}{d}日，下列成员于本机构所在地召开会议，就以下议程进行审议。",
              "items": ["主席宣布会议开始；", "宣读并通过上次会议纪要；", "汇报本期工作报告；", "审议拟定预算；", "其他事项。"],
              "delib": "经充分讨论，与会人员一致通过上述决议。会议无其他事项，遂告结束，并形成本纪要，由全体参会人员签字。"},
}


def build_minutes(rng, fk, lang):
    """Ata de reuniao realista: retorna {'intro':..., 'items':[...], 'delib':...}."""
    M = MINUTES.get(lang, MINUTES["en_US"])
    d = fk.date_object() if hasattr(fk, "date_object") else None
    day = d.day if d else 1
    year = d.year if d else 2024
    mon_i = (d.month - 1) if d else 0
    if lang == "zh_CN":
        mon = "%d月" % (mon_i + 1)
    else:
        mon = MONTHS.get(lang, MONTHS["en_US"])[mon_i]
    intro = M["intro"].format(d=day, m=mon, y=year)
    k = rng.randint(3, len(M["items"]))
    return {"intro": intro, "items": M["items"][:k], "delib": M["delib"]}


# ---------------------------------------------------------------------------
#  Declaracao / atestado (texto formal, uma assinatura)
# ---------------------------------------------------------------------------
DECLARATION = {
    "pt_BR": {"title": "DECLARAÇÃO",
              "body": "Declaro, para os devidos fins de direito, que {nome}, portador(a) do CPF nº {cpf}, {fato}. Por ser expressão da verdade, firmo a presente declaração para que produza seus efeitos legais.",
              "fatos": ["encontra-se em pleno gozo de seus direitos junto a esta entidade",
                        "prestou serviços a esta instituição durante o período indicado",
                        "não possui quaisquer pendências financeiras junto a este setor",
                        "participou integralmente das atividades a que foi convocado(a)",
                        "reside no endereço constante em nossos registros cadastrais"]},
    "en_US": {"title": "DECLARATION",
              "body": "I hereby declare, for all due legal purposes, that {nome}, holder of ID No. {cpf}, {fato}. As this is a true statement, I sign the present declaration so that it may produce its legal effects.",
              "fatos": ["is in full standing with this entity", "rendered services to this institution during the indicated period",
                        "has no outstanding obligations with this department", "fully attended the activities to which they were summoned",
                        "resides at the address on file in our records"]},
    "es_ES": {"title": "DECLARACIÓN",
              "body": "Declaro, a los efectos legales oportunos, que {nome}, con documento nº {cpf}, {fato}. Por ser cierto cuanto antecede, firmo la presente declaración.",
              "fatos": ["se halla al corriente de sus obligaciones con esta entidad", "prestó servicios a esta institución durante el periodo indicado",
                        "no mantiene deudas pendientes con este departamento", "asistió íntegramente a las actividades convocadas"]},
    "fr_FR": {"title": "DÉCLARATION",
              "body": "Je déclare, à toutes fins utiles, que {nome}, titulaire du document nº {cpf}, {fato}. Cette déclaration étant sincère, je la signe pour qu'elle produise ses effets.",
              "fatos": ["est à jour de ses obligations envers cette entité", "a fourni des services à cette institution durant la période indiquée",
                        "n'a aucune dette envers ce service", "a assisté à l'intégralité des activités convoquées"]},
    "de_DE": {"title": "ERKLÄRUNG",
              "body": "Ich erkläre hiermit zu allen rechtlichen Zwecken, dass {nome}, Ausweis-Nr. {cpf}, {fato}. Da dies der Wahrheit entspricht, unterzeichne ich die vorliegende Erklärung.",
              "fatos": ["bei dieser Einrichtung in gutem Stande ist", "im angegebenen Zeitraum Leistungen für diese Institution erbracht hat",
                        "keine offenen Verbindlichkeiten bei dieser Abteilung hat", "an allen einberufenen Tätigkeiten vollständig teilgenommen hat"]},
    "zh_CN": {"title": "声明",
              "body": "兹声明，{nome}（证件号：{cpf}），{fato}。上述情况属实，特此声明，以资证明。",
              "fatos": ["在本单位各项义务均无欠缺", "在所述期间为本机构提供了服务",
                        "在本部门无任何未结事项", "已完整参加所通知的各项活动"]},
}


def build_declaration(rng, fk, lang):
    """Declaracao formal (uma assinatura). Retorna {'title','body','place_date'}."""
    D = DECLARATION.get(lang, DECLARATION["en_US"])
    _, idv = format_id(rng, fk, lang, False)
    body = D["body"].format(nome=fk.name(), cpf=idv, fato=rng.choice(D["fatos"]))
    d = fk.date_object() if hasattr(fk, "date_object") else None
    cidade = fk.city() if hasattr(fk, "city") else "-"
    pd = "%s, %s" % (cidade, format_date_long(d, lang) if d else "-")
    return {"title": D["title"], "body": body, "place_date": pd}
