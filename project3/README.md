# Projeto Extração de Grafo de Conhecimento Clínico com Modelos de Linguagem e Consolidação Neuro-Simbólica
# Project Clinical Knowledge Graph Extraction with Language Models and Neuro-Symbolic Consolidation

## Slides

* **Apresentação (PDF):** [Extração de Grafos de Casos Clínicos (Modelos de Linguagem) - NoLarPing.pptx.pdf](<assets/slides/Extração de Grafos de Casos Clínicos (Modelos de Linguagem) - NoLarPing.pptx.pdf>)

## Demonstração Executável

* **Aplicação Web Interativa (Simulador de Pacientes Virtuais — Streamlit Cloud):** [no-lar-ping.streamlit.app](https://no-lar-ping.streamlit.app/)
* **Execução Local da Aplicação (`src/app/app.py`):**
  ```bash
  cd project3
  uv pip install -r requirements.txt
  streamlit run src/app/app.py
  ```
* **Documentação Técnica Complementar e Scripts:**
  * **Arquitetura e Treinamento do BioMistral-7B (LoRA):** [Mistral.md](Mistral.md)
  * **Documentação Detalhada dos Módulos do Simulador:** [src/app/README.md](src/app/README.md)
  * **Scripts de Preparação, Treino, Avaliação e Inferência:** [src/MInistralScripts/](src/MInistralScripts/) (`process_maccrobat.py`, `train_biomistral.py`, `eval_biomistral.py`, `infer_multicare.py`) e [src/kg/maccrobat_processing.py](src/kg/maccrobat_processing.py)
  * **Grafos Extraídos no MultiCaRe (JSONL):** [multicare_structured.jsonl](data/processed/graphs/BioMistral-7B/multicare_structured.jsonl)

## Metodologia

No Projeto 3, evoluímos a extração de grafos de conhecimento clínicos para uma **arquitetura híbrida neuro-simbólica**, combinando o ajuste fino (*fine-tuning*) supervisionado de um modelo de linguagem especializado no domínio biomédico (**BioMistral-7B** com adaptadores **LoRA**) a um **compilador semântico determinístico** em 9 etapas (`consolidate.py`), alimentando diretamente uma aplicação interativa de treinamento médico (**Simulador de Pacientes Virtuais**).

```
Corpus MACCROBAT 2020 (.txt/.ann) ──► [ process_maccrobat.py ] ──► Dataset SFT (ChatML/JSON)
                                                                            │
                                                                            ▼
MultiCaRe (cases.csv + metadata.csv) ──► [ infer_multicare.py ] ◄── BioMistral-7B + LoRA (H100)
                │                                  │
                │                                  ▼
                │                    multicare_structured.jsonl (JSON Bruto)
                │                                  │
                └──────────────► [ loader.py ] ◄───┘
                                       │
                                       ├──► Esquema MACCROBAT ──► [ consolidate.py ] (9 Etapas)
                                       ▼
                                 [ models.py ] (CaseGraph Canônico: KGNode + KGEdge)
                                       │
                                       ▼
                             Simulador de Pacientes Virtuais
                      ([ simulator.py ] + [ llm_agent.py ] + [ viz.py ] + [ app.py ])
```

### 1. Fine-Tuning Supervisionado do BioMistral-7B com LoRA (`train_biomistral.py`)

Para extrair entidades clínicas tipadas, atributos contextuais (`polarity` e `trend`) e relações inter-entidades diretamente de relatos clínicos não estruturados, realizamos o ajuste fino supervisionado (*Supervised Fine-Tuning* — SFT) do **BioMistral-7B** (modelo de 7,24 bilhões de parâmetros obtido por pré-treinamento contínuo do `Mistral-7B-v0.1` sobre o *PubMed Central Open Access Subset*):

* **Formatação e Particionamento:** O corpus **MACCROBAT 2020** (200 relatos clínicos anotados manualmente no padrão BRAT) foi convertido pelo script `process_maccrobat.py` em pares de instrução e resposta JSON (`70%` treino / 140 casos, `15%` validação / 30 casos, `15%` teste / 30 casos), utilizando o prompt:
  `"Extract clinical entities, attributes, relations, and temporal overlap groups from the text as valid JSON.\n\nCASE: <texto_clinico>"`.
* **Adaptação Eficiente em Parâmetros (LoRA):** Aplicamos LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`) sobre todas as projeções lineares de atenção e MLP (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) em precisão nativa `bfloat16` sobre GPU **NVIDIA H100 (80 GB HBM3)** no cluster SLURM (`ict-h100`).
* **Preservação do Encerramento Estrutural (`EOS`):** Configuramos `tokenizer.unk_token` como `pad_token` para não mascarar o token `</s>` na função de perda, permitindo que o modelo aprendesse exatamente o ponto de fechamento do JSON dentro da janela completa de `8192` tokens.

~~~python
# Alinhamento de padding para preservar </s> na loss e configuração LoRA (train_biomistral.py)
tokenizer.pad_token = tokenizer.unk_token
tokenizer.padding_side = "right"

peft_config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
)
~~~

### 2. Engenharia de Robustez na Geração de JSON (`eval_biomistral.py`)

Durante a validação, identificamos que penalidades de repetição agressivas (`repetition_penalty=1.15` e `no_repeat_ngram_size=12`) induziam o modelo a omitir aspas em valores enumerados repetidos (gerando `"type": BEFORE` em vez de `"type": "BEFORE"`), invalidando o *parsing* de JSONs semanticamente completos. Resolvemos o gargalo em duas frentes:

1. **Calibração da Decodificação:** Adoção de *Greedy Decoding* (`do_sample=False`), redução de `repetition_penalty` para `1.08` e remoção de `no_repeat_ngram_size` (`None`).
2. **Saneamento Sintático Determinístico (`sanitize_json_syntax`):** Pós-processamento via expressões regulares que restaura aspas ausentes em valores de `"type"` e remove vírgulas residuais antes de `]` ou `}`, acoplado a um *fallback* opcional com `json_repair` para casos que atinjam o limite de `8192` tokens.

~~~python
def sanitize_json_syntax(text: str) -> str:
    """Corrige valores de 'type' sem aspas (ex: \"type\": BEFORE -> \"type\": \"BEFORE\") e vírgulas sobrando."""
    text = re.sub(r'("type"\s*:\s*)([A-Za-z_][A-Za-z0-9_-]*)(\s*[,}])', r'\1"\2"\3', text)
    text = re.sub(r',\s*([\]}])', r'\1', text)
    return text
~~~

### 3. Inferência em Larga Escala no MultiCaRe (`infer_multicare.py`)

O adaptador LoRA selecionado (checkpoint da Época 2, ponto mínimo de `eval_loss`) foi aplicado em lote (`batch_size=12`, `max_new_tokens=8192`) sobre os relatos clínicos completos de `data/raw/multiCare/cases.csv`. O pipeline preserva os metadados demográficos (`article_id`, `age`, `gender`) e implementa persistência incremental (`flush()` por lote) com retomada automática por `case_id` em `multicare_structured.jsonl`.

### 4. Consolidação Neuro-Simbólica Determinística (`consolidate.py`)

Embora altamente expressiva, a saída bruta no esquema MACCROBAT fragmenta conceitos clínicos em múltiplos *spans* linguísticos isolados (ex.: separando dosagens `"10 mg"`, prazos `"por 5 dias"` e regiões anatômicas em nós independentes conectados por `MODIFY`), mistura achados objetivos de exames com queixas subjetivas em `SIGN_SYMPTOM` e pode conter repetições geradas pelo LLM. Para transformar essa saída em um grafo clínico compacto e acionável, implementamos em `src/app/consolidate.py` um compilador semântico determinístico em **9 etapas sequenciais** (`consolidate_maccrobat_graph`):

1. **Colapso Canônico de `PATIENT`:** Filtra pronomes vazios e referências a terceiros (`_PATIENT_STOPWORDS`, como `"he"`, `"she"`, `"parents"`, `"outside surgeon"`), ordena os descritores válidos via `_PATIENT_PART_ORDER` (`AGE`, `SEX`, `PERSONAL_BACKGROUND`, `OCCUPATION`) e unifica-os em um único nó `PATIENT`.
2. **Fusão Segura de Correferências (`IDENTICAL`):** Agrupa entidades equivalentes respeitando compatibilidade estrita de tipos e hierarquia clínica (`_TYPE_PRIORITY`), impedindo fusões espúrias entre exames e diagnósticos (ex.: `"chest CT"` $\neq$ `"bilateral pulmonary embolism"`).
3. **Reconexão de Arestas, Reparo Temporal e Quebra de 2-Ciclos:** Converte arestas temporais (`BEFORE`/`AFTER`) originadas de durações (`_DURATION_RAW_TYPES`) em arestas `MODIFY` (ex.: `"3-day" --AFTER--> "pain"`) e quebra ciclos simétricos `MODIFY` com base em `_TYPE_PRIORITY`.
4. **Dobramento Iterativo *Bottom-Up* de Cadeias `MODIFY`:** Executa até 8 passagens topológicas absorvendo modificadores folha (`_FOLDABLE_RAW_TYPES`, abrangendo 22 categorias como `DOSAGE`, `LAB_VALUE`, `DURATION`, `SEVERITY` e `BIOLOGICAL_STRUCTURE`) diretamente para os atributos internos (`duration`, `values`, `modifiers`) dos nós clínicos centrais.
5. **Poda de Andaimes Narrativos e Ruído de Desfecho:** Remove nós residuais de contexto narrativo (`_STOP_CONTEXT_RAW_TYPES`) e frases pós-operatórias anotadas como sintoma (`_OUTCOME_NOISE`, como `"doing well"`, `"asymptomatic"`, `"complete resolution"`).
6. **Reclassificação Determinística (`SYMPTOM` $\rightarrow$ `FINDING`):** Promove sinais objetivos de exames físicos, laboratoriais ou de imagem a `FINDING` por meio de padrões léxicos (`_FINDING_PATTERNS` com >60 radicais clínicos), co-ocorrência em `overlap_groups` com procedimentos ou ocorrência posterior ao primeiro exame diagnóstico (`first_proc_order`).
7. **Poda de Micro-Etapas Cirúrgicas Genéricas:** Descarta verbos intraoperatórios de baixo nível (`_GENERIC_TREATMENT_STEPS`, como `"incised"`, `"suturado"`, `"closed"`) sempre que houver um tratamento específico identificado no caso.
8. **Deduplicação Semântica:** Neutraliza *loops* de repetição do LLM agrupando nós pela chave canônica `(type, text.lower().strip(), polarity.upper())` e mesclando seus atributos acumulados.
9. **Síntese de Arestas Clínicas Padronizadas:** Substitui relações ruidosas (`OVERLAP`, `BEFORE`, `AFTER`, `CAUSE`) por arestas clínicas direcionadas e interpretáveis (`HAS_SYMPTOM`, `UNDERWENT_PROCEDURE`, `SUPPORTS`, `TREATED_BY`), preservando estritamente a polaridade `POS`/`NEG`.

### Confronto com Trabalho Anterior

A tabela abaixo sintetiza a evolução metodológica desde o extrator baseado em regras do **Projeto 1**, passando pelos classificadores estatísticos e neurais clássicos do **Projeto 2**, até a arquitetura híbrida do **Projeto 3**:

| Dimensão | Projeto 1 (Regras + spaCy) | Projeto 2 (ML Clássico & MLP) | Projeto 3 (BioMistral-7B LoRA + Consolidação) |
| :--- | :--- | :--- | :--- |
| **Extração e Modelagem** | Regex + POS-tagging + dicionários estáticos e janela de negação heurística. | Regressão Logística em cascata (*Stacking* com N-gramas 1–5) e MLP com *Weak Supervision*. | *Fine-tuning* supervisionado do **BioMistral-7B** com **LoRA** em H100 + consolidação simbólica em 9 etapas. |
| **Fontes de Dados** | Amostra do MultiCaRe. | Amostra do MultiCaRe + 15 casos anotados sinteticamente para treino/teste. | **MACCROBAT 2020** (200 relatos anotados por especialistas) + **MultiCaRe** completo. |
| **Representação Semântica** | Triplas simples sem atributos; sintomas negados eram apenas descartados. | Triplas planas de 6 tipos de nós e 5 relações, sem polaridade explícita ou tendência temporal. | Entidades tipadas com **polaridade (`POS`/`NEG`)**, **tendência (`INCREASE`/`DECREASE`)**, valores, dosagens e durações dobrados. |
| **Consumo / Aplicação** | Grafos estáticos em HTML (PyVis). | Grafos estáticos em HTML + relatório comparativo de Macro-F1. | **Simulador de Pacientes Virtuais** interativo em Streamlit com máquina de estados, chat clínico, SVG em 5 camadas e *debriefing*. |

#### Comparação Experimental Quantitativa no MultiCaRe (P2 vs. P3)

Para avaliar o impacto prático da nova arquitetura na aplicação clínica, confrontamos os grafos extraídos pela melhor abordagem do Projeto 2 (**Regressão Logística**) contra o pipeline do Projeto 3 (**BioMistral-7B + `consolidate.py`**) usando o critério rigoroso de jogabilidade clínica (`is_playable`: exigência simultânea de ao menos um sintoma `POS`, um procedimento diagnóstico e um diagnóstico confirmado `POS`):

| Indicador de Desempenho no MultiCaRe | P2 (Regressão Logística) | P3 (BioMistral-7B + Consolidate) | Variação e Impacto |
| :--- | :---: | :---: | :--- |
| **Casos Totais Avaliados** | 44 casos | **56 casos** (54/56 JSON válidos — 96,4%) | **+27,3%** de cobertura de casos |
| **Volume Total de Nós** | 1.780 nós (média: 40,5 nós/caso) | **2.650 nós** (média: 47,3 nós/caso) | **+48,9%** total (+16,8% nós/caso) |
| **Volume Total de Arestas** | 1.901 arestas (média: 43,2 arestas/caso) | **2.305 arestas** (média: 41,2 arestas/caso) | **+21,2%** total (maior concisão relacional) |
| **Casos Clínicos Jogáveis (`is_playable`)** | 34,1% (15 / 44 casos) | **57,1% (32 / 56 casos)** | **+23,0 p.p.** (> **2x** casos aptos para simulação) |

Além de mais que dobrar o número absoluto de casos jogáveis (de 15 para 32), o pipeline do Projeto 3 elimina falsas pistas diagnósticas ao preservar a marcação de negação (`polarity="NEG"` em expressões como *"sem febre"* ou *"infarto descartado"*), impedindo que sintomas ou diagnósticos excluídos sejam tratados como presentes pelo simulador.

## Trabalhos Estudados

* **Labrak et al. (2024) — *BioMistral: A Collection of Open-Source Pretrained Large Language Models for Medical Domains*:** Fundamentação do modelo base (`BioMistral-7B`), pré-treinado continuamente sobre o *PubMed Central Open Access Subset* a partir do Mistral-7B-v0.1.
* **Jiang et al. (2023) — *Mistral 7B*:** Base arquitetural para compreensão de contextos longos clínicos com baixo consumo de memória via *Grouped-Query Attention* (GQA) e *Sliding Window Attention* (SWA).
* **Hu et al. (2022) — *LoRA: Low-Rank Adaptation of Large Language Models*:** Técnica de adaptação eficiente utilizada para especializar o BioMistral-7B na geração de grafos JSON sem perda do conhecimento biomédico pré-treinado.
* **Caufield et al. (2019) — *MACCROBAT: Manual Annotation of Clinical Case Reports*:** Esquema fino de anotação biomédica (entidades, modificadores, polaridade, tendência temporal e grupos de sobreposição) utilizado como supervisão e referência estrutural.
* **Nievas Offidani et al. (2025) — *MultiCaRe Dataset*:** Corpus multimodal de relatos de casos clínicos do PubMed Central sobre o qual realizamos a inferência em larga escala e a extração de metadados bibliográficos e termos MeSH.

## Fonte de Dados Adicionais

Como complemento ao conjunto de dados **MultiCaRe**, integramos duas fontes estruturais fundamentais:

* **MACCROBAT 2020 (*Manual Annotation of Clinical Case Reports*):**
   * **Link:** [figshare.com/articles/dataset/MACCROBAT2018/9764942](https://figshare.com/articles/dataset/MACCROBAT2018/9764942)
   * **Resumo:** Conjunto de **200 relatos de casos clínicos** anotados manualmente por especialistas humanos no formato BRAT (arquivos pareados `.txt` e `.ann`), contemplando mais de 30 categorias semânticas biomédicas (`Sign_symptom`, `Disease_disorder`, `Diagnostic_procedure`, `Therapeutic_procedure`, `Medication`, `Dosage`, `Lab_value`, `Biological_structure`, etc.), atributos explícitos de polaridade (`POS`/`NEG`) e tendência (`INCREASE`/`DECREASE`), relações dirigidas (`MODIFY`, `IDENTICAL`, `BEFORE`, `AFTER`, `OVERLAP`) e grupos de co-ocorrência temporal (`* OVERLAP`).
   * **Papel no Projeto:** Utilizado para o treinamento supervisionado (SFT com LoRA) e validação quantitativa estrita do **BioMistral-7B** (`src/MInistralScripts/process_maccrobat.py` e `src/kg/maccrobat_processing.py`), fornecendo a supervisão de alta granularidade ausente no MultiCaRe.

## Modelo Lógico

Para suportar múltiplos extratores (regras, ML clássico, JSONs curados e saídas consolidadas do BioMistral-7B) de forma agnóstica ao formato de entrada, definimos em `src/app/models.py` um modelo lógico de **grafo de propriedades direcionado** (`CaseGraph`) composto por **10 tipos canônicos de nós** e **12 tipos canônicos de arestas**:

* **Tipos Canônicos de Nós (`NODE_TYPES`):**
  * `PATIENT`: Identidade demográfica consolidada do paciente (ex.: *44-year-old woman*).
  * `SYMPTOM`: Queixas subjetivas e sintomas clínicos relatados (ex.: *abdominal pain*, *nausea*).
  * `HISTORY`: Antecedentes pessoais, comorbidades prévias e histórico familiar.
  * `PROCEDURE`: Exames laboratoriais, exames de imagem e procedimentos diagnósticos/cirúrgicos (ex.: *computed tomography*, *EUS-FNA*).
  * `FINDING`: Achados objetivos clínicos, radiológicos, laboratoriais ou anatomopatológicos (ex.: *mucinous pancreatic cystic neoplasm*, *mucosal abnormality*).
  * `VALUE`: Medidas quantitativas isoladas (absorvidas nos atributos dos nós clínicos após consolidação).
  * `DIAGNOSIS`: Hipóteses diagnósticas confirmadas ou diferenciais (ex.: *gastric duplication cyst*).
  * `MEDICATION`: Fármacos administrados ou prescritos (ex.: *enoxaparin*).
  * `TREATMENT`: Intervenções terapêuticas e cirúrgicas (ex.: *distal pancreatectomy*).
  * `CONTEXT`: Marcos temporais e eventos narrativos auxiliares (podados após o dobramento em `consolidate.py`).
* **Atributos Semânticos Enriquecidos (`KGNode.attrs`):** `polarity` (`POS`/`NEG`), `trend` (`INCREASE`/`DECREASE`/`STAY`), `duration`, `modifiers`, `values` (ou `value` + `unit`), `raw_type`, `aliases`, `overlap_groups`, `evidence`, `cui` e `norm`.
* **Tipos Canônicos de Arestas Dirigidas (`RELATION_TYPES`):**
  * **Relações Clínicas Principais:** `HAS_SYMPTOM` (`PATIENT` $\rightarrow$ `SYMPTOM`/`HISTORY`), `UNDERWENT_PROCEDURE` (`PATIENT` $\rightarrow$ `PROCEDURE`), `SUPPORTS` (`PROCEDURE` $\rightarrow$ `FINDING` e `FINDING`/`PROCEDURE` $\rightarrow$ `DIAGNOSIS`), `TREATED_BY` (`DIAGNOSIS` $\rightarrow$ `TREATMENT`/`MEDICATION`) e `HAS_VALUE`.
  * **Relações Estruturais Intermediárias (MACCROBAT):** `MODIFY`, `SUB_PROCEDURE`, `OVERLAP`, `BEFORE`, `AFTER`, `IDENTICAL` e `CAUSE`.

A figura abaixo ilustra o impacto estrutural do modelo lógico antes e depois da consolidação neuro-simbólica no caso `PMC5137649_01` (reduzindo de 107 nós e 64 arestas para 38 nós clínicos autocontidos e 44 arestas direcionadas, com `0` nós residuais de `CONTEXT` ou `VALUE`):

![Comparação Antes e Depois da Consolidação Neuro-Simbólica — PMC5137649_01](assets/images/before_after_PMC5137649_01.png)

## Análises que podem ser realizadas

* **Desambiguação Clínica por Polaridade e Evolução Temporal:** Diferenciação rigorosa entre achados presentes (`polarity="POS"`) e sintomas/diagnósticos explicitamente descartados (`polarity="NEG"`), além do rastreamento de progressão clínica (`trend="INCREASE"` ou `"DECREASE"`), viabilizando estudos precisos de diagnóstico diferencial sem falsos positivos.
* **Auditoria de Compactação Semântica sem Perda de Informação:** Mensuração da taxa de compressão topológica (`consolidate.py`), verificando como modificadores numéricos, dosagens e durações temporais são dobrados nos atributos internos (`display_text()`) sem perda de precisão clínica.
* **Análise de Jogabilidade e Trajetória Diagnóstica (`is_playable` e `findings_coverage`):** Avaliação automática da completude da cadeia clínica (`PATIENT` $\rightarrow$ `SYMPTOM` $\rightarrow$ `PROCEDURE` $\rightarrow$ `FINDING` $\rightarrow$ `DIAGNOSIS` $\rightarrow$ `TREATMENT`) e medição do desempenho de estudantes de medicina durante simulações (taxa de descoberta de achados-chave, exames desnecessários solicitados e acurácia diagnóstica/terapêutica).
* **Correlação Bibliográfica e Epidemiológica (PubMed / MeSH):** Cruzamento das entidades e relações extraídas com descritores MeSH, faixa etária e sexo dos pacientes do MultiCaRe para identificar padrões clínicos recorrentes na literatura médica.

## Ferramentas

* **PyTorch (`bfloat16`), Hugging Face `transformers`, `peft` (LoRA), `trl` (`SFTTrainer`) & `datasets`:** Infraestrutura central de treinamento supervisionado, manipulação de templates de chat e inferência em lote do **BioMistral-7B**.
* **Cluster SLURM (`ict-h100`) / Singularity / NVIDIA H100 (80 GB HBM3):** Ambiente de computação de alto desempenho utilizado para o *fine-tuning* com janela de `8192` tokens e inferência em lote no MultiCaRe.
* **Expressões Regulares (`re`) & `json_repair`:** Saneamento sintático determinístico das saídas JSON do LLM (`sanitize_json_syntax`) e implementação das regras léxicas de consolidação (`_FINDING_PATTERNS`, `_OUTCOME_NOISE`).
* **Biblioteca Padrão Python (`dataclasses`, `ast`, `hashlib`, `urllib.request`):** Engenharia de software leve e sem dependências pesadas para o motor de simulação (`simulator.py`), consolidação de grafos (`consolidate.py`) e cliente REST multi-provedor (`llm_agent.py`).
* **Streamlit (`app.py`) & HTML5 / CSS3 / SVG / JavaScript (`viz.py`):** Interface web interativa com renderização vetorial progressiva em 5 camadas semânticas, suporte a *drag*, *pan*, *zoom* e inspeção de metadados em tempo real.
* **Pandas, NumPy, Matplotlib:** Manipulação tabular, análise de métricas e plotagem das curvas de perda (`loss_curve.png`).

## Resultados

### 1. Convergência do Treinamento e Validação Estrita no MACCROBAT

Durante o *fine-tuning* ao longo de 5 épocas, a perda de treinamento (`Train Loss`) caiu continuamente de **0,256** para **0,033**, enquanto a perda de validação (`Val Loss`) atingiu seu mínimo na **Época 2 (0,271)** antes de subir progressivamente até **0,338** na Época 5 (indicando início de *overfitting* devido ao tamanho reduzido de 140 exemplos de treino). Assim, selecionamos o adaptador da **Época 2** para avaliação e inferência:

![Curva de Perda de Treino e Validação — BioMistral-7B LoRA](assets/images/loss_curve.png)

Na avaliação estrita sobre os **30 documentos do split de teste do MACCROBAT** (exigindo correspondência exata de texto normalizado e categoria semântica entre mais de 30 classes finas, independentemente dos IDs internos `N1..Nk`):

* **Conformidade Sintática (JSON Válido):** **100,0% (30 / 30 documentos)** sem falhas de sintaxe.

| Nível de Avaliação (Strict Exact Match) | Precisão (P) | Revocação (R) | F1-Score | Verdadeiros Positivos (TP) | Falsos Positivos (FP) | Falsos Negativos (FN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Entidades (`text` + `type`)** | 55,71% | 59,65% | **57,61%** | 2.133 | 1.696 | 1.443 |
| **Entidades + Atributos (`polarity` + `trend`)** | 54,64% | 58,50% | **56,50%** | 2.092 | 1.737 | 1.484 |
| **Relações Inter-Entidades (`source`, `type`, `target`)** | 25,02% | 26,47% | **25,72%** | 600 | 1.798 | 1.667 |

### 2. Inferência em Larga Escala e Compactação Neuro-Simbólica no MultiCaRe

Na inferência direta sobre relatos clínicos não estruturados do **MultiCaRe**, o modelo alcançou **96,4% de conformidade JSON válida (54 de 56 casos)**. A aplicação subsequente do compilador simbólico `consolidate.py` promoveu uma compactação expressiva sem descarte de informação clínica:

* **Redução Estrutural de Nós (`-63,0%`):** De **7.160 nós brutos** (média de 127,9 nós/caso) para **2.650 nós consolidados** (média de 47,3 nós/caso).
* **Redução Estrutural de Arestas (`-48,1%`):** De **4.439 conexões brutas** (média de 79,3 arestas/caso) para **2.305 arestas clínicas padronizadas** (média de 41,2 arestas/caso).
* **Preservação Integral via Dobramento:** Todos os modificadores absorvidos (`duration`, `values`, `modifiers`, `trend`) permanecem ancorados nos atributos internos dos nós clínicos e são exibidos dinamicamente via `display_text()` e *tooltips* interativos.

### Aplicação

Para demonstrar o valor prático do grafo de conhecimento extraído, desenvolvemos o **Simulador de Pacientes Virtuais** (`src/app/`), uma plataforma educacional em **Streamlit** na qual estudantes de medicina investigam casos clínicos reais do MultiCaRe sem *spoilers*:

1. **Fase 1 — Anamnese Interativa sem Spoilers (`simulator.py` & `llm_agent.py`):** O estudante inicia a consulta conhecendo apenas o perfil demográfico do paciente e a queixa principal (primeiro sintoma `POS`). Ao entrevistar o paciente via chat, sintomas secundários e antecedentes ocultos são desbloqueados progressivamente por correspondência léxica, expansão de sinônimos clínicos (`_INTERVIEW_SYNONYMS`) ou raciocínio conversacional ancorado estritamente nos nós desbloqueados (`unlocked_facts`), enquanto itens negados (`polarity="NEG"`) são respondidos como ausentes.
2. **Fase 2 — Investigação Diagnóstica com Exames Distratores (*Decoys*):** O menu de solicitação de exames mistura os procedimentos reais do caso a **4 exames distratores** amostrados de outros casos, exigindo discernimento clínico. Cada exame solicitado revela seus achados (`FINDING`), valores laboratoriais (`VALUE`) e trechos de evidência textual.
3. **Fase 3 — Evolução Visual Progressiva em SVG (`viz.py`):** À medida que o estudante coleta informações, um grafo vetorial SVG autocontido (com suporte a *drag*, *pan*, *zoom* e inspetor de atributos ao clique) é construído em tempo real ao longo de **5 camadas semânticas horizontais**:
   * **Camada 0:** `PATIENT` e `CONTEXT` basal;
   * **Camada 1:** `SYMPTOM` e `HISTORY` descobertos;
   * **Camada 2:** `PROCEDURE` solicitados;
   * **Camada 3:** `FINDING` e `VALUE` revelados;
   * **Camada 4:** `DIAGNOSIS`, `MEDICATION` e `TREATMENT` (desbloqueados no *debriefing*).
4. **Fase 4 — Submissão de Hipótese, Avaliação Quantitativa e *Debriefing* PubMed (`app.py`):** Ao submeter o diagnóstico suspeito e a conduta terapêutica proposta, o sistema calcula a pontuação ponderada (*Recall* + similaridade de *Jaccard*), apura a cobertura de achados-chave (`findings_coverage`), exibe o grafo completo destacando nós descobertos versus perdidos (*tracejados*), gera *feedback* pedagógico de preceptor clínico e disponibiliza o relato original completo com link direto para o estudo no **PubMed**.

## Como Modelos de Linguagem foram Usados

Diferentemente dos Projetos 1 e 2, neste projeto os Modelos de Linguagem atuam tanto como **motor central de extração** quanto como **componente opcional de interação pedagógica** na aplicação:

1. **Extração Estruturada de Grafos Clínicos (BioMistral-7B + LoRA):** Modelo de linguagem biomédico ajustado via SFT/LoRA sobre o MACCROBAT 2020 e executado em lote sobre o MultiCaRe (`src/MInistralScripts/`) para extrair entidades tipadas, polaridade clínica (`POS`/`NEG`), tendência temporal (`INCREASE`/`DECREASE`) e relações inter-entidades em formato JSON estruturado.
2. **Simulação Conversacional de Paciente e Preceptoria Clínica (`src/app/llm_agent.py`):** Integração leve via chamadas REST (sem SDKs externos) com suporte a **Google Gemini** (`gemini-2.5-flash`), **OpenAI / Ollama / Groq / OpenRouter** (`gpt-4o-mini` ou modelos locais) e um **Modo Offline determinístico** padrão. O LLM recebe exclusivamente os fatos já desbloqueados no grafo (`unlocked_facts`) sob restrições estritas para responder como o paciente sem vazar o diagnóstico e, ao final, atuar como preceptor médico no *debriefing*.
3. **Apoio ao Desenvolvimento, Visualização e Documentação:** Suporte na estruturação modular da interface Streamlit (`app.py`), renderização interativa SVG/JS (`viz.py`), elaboração dos scripts de avaliação/consolidação e organização da documentação técnica e slides de apresentação.

## Referências Bibliográficas

* Labrak, Y., Bazoge, A., Morin, E., Gourraud, P.-A., Rouvier, M., & Dufour, R. (2024). *BioMistral: A Collection of Open-Source Pretrained Large Language Models for Medical Domains*. Findings of the Association for Computational Linguistics: ACL 2024, 5848–5864. https://doi.org/10.18653/v1/2024.findings-acl.348
* Jiang, A. Q., Sablayrolles, A., Mensch, A., Bamford, C., Chaplot, D. S., de las Casas, D., ... & Sayed, W. E. (2023). *Mistral 7B*. arXiv preprint arXiv:2310.06825. https://arxiv.org/abs/2310.06825
* Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. International Conference on Learning Representations (ICLR 2022). https://arxiv.org/abs/2106.09685
* Caufield, J. H., Zhou, Y., Bai, Y., Liem, D. A., Garlid, A. O., Chang, K.-W., Sun, Y., Ping, P., & Wang, W. (2019). *A comprehensive typing system for information extraction from clinical narratives* (MACCROBAT). medRxiv / Figshare Dataset. https://doi.org/10.6084/m9.figshare.9764942
* Nievas Offidani, M., Roffet, F., González Galtier, M. C., Massiris, M., & Delrieux, C. (2025). *An Open-Source Clinical Case Dataset for Medical Image Classification and Multimodal AI Applications* (MultiCaRe). Data 2025, 10(8), 123. https://doi.org/10.3390/DATA10080123
* Ji, S., Pan, S., Cambria, E., Marttinen, P., & Yu, P. S. (2022). *A Survey on Knowledge Graphs: Representation, Acquisition, and Applications*. IEEE Transactions on Neural Networks and Learning Systems, 33(2), 494–514. https://doi.org/10.1109/TNNLS.2021.3070843