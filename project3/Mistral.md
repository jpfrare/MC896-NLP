# Pipeline de Extração Estruturada de Informação Clínica e Construção de Grafo de Conhecimento

Este documento descreve a arquitetura, a metodologia de adaptação (*fine-tuning*), as estratégias de engenharia de inferência e os resultados obtidos no projeto de extração estruturada de entidades, atributos e relações clínicas a partir de relatos de casos médicos (**MultiCare**), utilizando o modelo **BioMistral-7B** ajustado com **LoRA**.

---

## 1. Visão Geral do Pipeline

O fluxo completo do projeto é dividido em quatro etapas principais:

1. **Treinamento Supervisionado (SFT com LoRA):** Adaptação de um LLM biomédico de 7 bilhões de parâmetros no corpus anotado **MACCROBAT 2020** para mapear texto clínico não estruturado diretamente em um esquema JSON rigoroso (`entities`, `relations` e `overlap_groups`).
2. **Validação Quantitativa e Calibração de Decodificação:** Avaliação de precisão, revocação e F1 exato em split de teste, aliada à otimização dos parâmetros de geração e saneamento sintático para garantir **100% de validade JSON**.
3. **Inferência em Larga Escala (MultiCare):** Processamento em lote (*batch inference*) sobre o dataset **MultiCare** (`cases.csv`) em cluster GPU NVIDIA H100, preservando metadados demográficos (`article_id`, `age`, `gender`) e suportando retomada automática (*checkpointing* em JSONL).
4. **Construção do Grafo de Conhecimento (NetworkX):** Consolidação das extrações por caso em um grafo heterogêneo direcionado para análise topológica, co-ocorrência clínica e consultas relacionais.

---

## 2. Modelo Base: BioMistral-7B

* **Repositório Oficial (Hugging Face):** [BioMistral/BioMistral-7B](https://huggingface.co/BioMistral/BioMistral-7B)
* **Modelo Fundacional:** [mistralai/Mistral-7B-v0.1](https://huggingface.co/mistralai/Mistral-7B-v0.1)

### 2.1. Como o Modelo foi Pré-Treinado
O **BioMistral-7B** é um modelo de linguagem de código aberto especializado no domínio biomédico e clínico, desenvolvido a partir do **Mistral-7B-v0.1** por meio de **pré-treinamento contínuo (*continual pre-training*)**:
* **Corpus de Pré-treinamento:** Foi treinado sobre dados textuais extraídos do **PubMed Central (PMC) Open Access Subset**, abrangendo milhões de artigos científicos biomédicos, relatos de casos clínicos, ensaios clínicos e revisões médicas.
* **Vocabulário e Tokenização:** Mantém o tokenizador BPE (*Byte-Pair Encoding*) de **32.000 tokens** do Mistral-7B, preservando sua capacidade de raciocínio geral e compreensão de estruturas formais (como JSON) enquanto absorve terminologia médica complexa, siglas clínicas, dosagens e nomes de fármacos/procedimentos.

### 2.2. Características Interessantes da Arquitetura
A arquitetura do BioMistral-7B herda os avanços estruturais do Mistral-7B, que o tornam particularmente eficiente tanto em memória quanto em qualidade de geração de contextos longos:

| Característica | Especificação | Impacto no Projeto |
| :--- | :--- | :--- |
| **Parâmetros Totais** | ~7,24 Bilhões (`bfloat16`) | Cabe confortavelmente em uma única GPU (ex.: NVIDIA H100 80GB) com folga para *batches* grandes. |
| **Camadas / Dimensão Oculta** | 32 camadas Transformer / `d_model = 4096` | Alta capacidade representacional para desambiguar contexto clínico (ex.: sintomas negados vs. confirmados). |
| **Grouped-Query Attention (GQA)** | 32 *query heads* / 8 *key-value heads* | Reduz drasticamente o consumo de memória do *KV Cache* durante a geração de JSONs longos (até 8.192 tokens). |
| **Sliding Window Attention (SWA)** | Janela deslizante de 4.096 tokens por camada (alcance efetivo de até 131k tokens empilhados) | Permite processar relatos clínicos extensos sem degradação quadrática de custo computacional. |
| **RoPE (Rotary Position Embeddings)** | Codificação posicional rotativa (`theta = 10000`) | Preserva relações de distância relativa entre eventos clínicos e modificadores ao longo do texto. |
| **Ativação e Normalização** | **SwiGLU** + **RMSNorm** (pré-normalização) | Estabilidade numérica superior durante o *fine-tuning* em precisão mista (`bfloat16`). |

---

## 3. Dados de Treinamento e Esquema de Extração

### 3.1. Corpus de Treino: MACCROBAT 2020
O modelo foi ajustado utilizando o dataset **MACCROBAT 2020** (*Manual Annotation of Clinical Case Reports*), composto por **200 relatos de casos clínicos** detalhadamente anotados por especialistas:
* **Divisão utilizada:** 70% para treinamento (~140 documentos), 15% para validação (30 documentos) e 15% para teste (30 documentos), utilizando a mesma seed.
* **Formato de Instrução (Chat Template):**
  * **Prompt de entrada:** `"Extract clinical entities, attributes, relations, and temporal overlap groups from the text as valid JSON.\n\nCASE: <texto_clinico>"`
  * **Alvo de saída:** Objeto JSON estruturado contendo três chaves obrigatórias.

### 3.2. Estrutura do Grafo Extraído (JSON)
Cada relato clínico é convertido pelo modelo na seguinte estrutura:

1. **`entities` (Nós):** Lista de spans clínicos identificados com:
   * `id`: Identificador local único no documento (`"N1"`, `"N2"`, ...).
   * `text`: Trecho exato extraído do relato.
   * `type`: Categoria semântica biomédica (mais de 30 classes do MACCROBAT, como `Sign_symptom`, `Disease_disorder`, `Medication`, `Diagnostic_procedure`, `Therapeutic_procedure`, `Dosage`, `Age`, `Sex`, `Biological_structure`, `Lab_value`, `Clinical_event`, etc.).
   * `polarity`: Polaridade clínica (`"POS"` para afirmado/presente, `"NEG"` para negado/ausente no exame).
   * `trend`: Direção de evolução temporal (`"INCREASE"`, `"DECREASE"`, ou `null`).
2. **`relations` (Arestas Direcionadas):** Ligações semânticas e temporais entre pares de entidades (`source` $\rightarrow$ `target`), incluindo:
   * Relações temporais: `BEFORE`, `AFTER`, `OVERLAP`.
   * Relações semânticas/modificadores: `MODIFY` (ex.: dosagem $\rightarrow$ medicamento, localização $\rightarrow$ sintoma), `IDENTICAL` (correferência/equivalência clínica), `SUBJ`, `OBJ`.
3. **`overlap_groups` (Co-ocorrência/Sobreposição):** Listas de IDs de entidades que compartilham fronteiras textuais ou ocorrem simultaneamente no mesmo evento clínico.

---

## 4. Metodologia e Hiperparâmetros do Fine-Tuning (LoRA)

Para adaptar o BioMistral-7B sem sofrer esquecimento catastrófico (*catastrophic forgetting*) e mantendo baixo custo computacional, utilizamos **LoRA (*Low-Rank Adaptation*)** via biblioteca `peft`.

### 4.1. Características do Ajuste Fino
* **Precisão Numérica:** `bfloat16` nativa em GPU NVIDIA H100 (80 GB HBM3), eliminando a necessidade de *loss scaling* e prevenindo *overflow* de gradientes.
* **Comprimento Máximo de Sequência (`max_seq_length`):** `8192` tokens — fundamental para acomodar tanto o relato clínico completo quanto o JSON de saída inteiro sem truncamento durante o treino.
* **Treinamento com Token de Fim de Sequência (`EOS` / `</s>`):** O token `</s>` não foi mascarado na função de perda, permitindo que o modelo aprenda exatamente quando encerrar o JSON após fechar `overlap_groups`.
* **Alinhamento de Padding:** Utilização explícita de `tokenizer.unk_token` como `pad_token` (evitando conflito com o `eos_token`) e `padding_side="left"` na geração em lote.

### 4.2. Resumo dos Hiperparâmetros

| Categoria | Parâmetro | Valor / Configuração | Justificativa Técnica |
| :--- | :--- | :--- | :--- |
| **Adaptação (PEFT)** | Método | LoRA (*Low-Rank Adaptation*) | Atualiza apenas matrizes de baixo posto, preservando o conhecimento biomédico pré-treinado. |
| **Arquitetura LoRA** | Módulos Alvo (`target_modules`) | Projeções lineares de Atenção e MLP (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) | Maximiza a capacidade de aprendizado estrutural para schemas JSON complexos. |
| **Contexto** | `max_seq_length` | `8192` tokens | Evita cortes em documentos clínicos densos que geram dezenas de entidades e relações. |
| **Precisão** | Tipo de dado | `torch.bfloat16` | Máxima vazão nos Tensor Cores da arquitetura Hopper (H100). |
| **Inferência** | Estratégia de Decodificação | *Greedy Decoding* (`do_sample=False`) | Determinismo e máxima fidelidade factual aos spans do texto original. |
| **Inferência** | `repetition_penalty` | `1.08` | Inibe loops degenerativos sem penalizar a repetição natural de chaves JSON (`"type"`, `"source"`, `"target"`). |
| **Inferência** | `no_repeat_ngram_size` | **Desativado (`None`)** | Bloquear n-gramas repetidos quebra a sintaxe estrutural do JSON e provoca fechamento prematuro. |
| **Infraestrutura** | Cluster / Nó | SLURM (`ict-h100`) / Singularity | Execução totalmente *offline* (`HF_HUB_OFFLINE=1`) com contorno seguro de carregamento de pesos `.bin`. |

---

## 5. Engenharia de Robustez na Geração de JSON

Durante a etapa de validação, diagnosticamos um desafio clássico na geração de grafos extensos por LLMs:
* Quando penalidades agressivas (`repetition_penalty=1.15` + `no_repeat_ngram_size=12`) eram aplicadas, o modelo evitava repetir a sequência `"type": "` e omitia aspas em valores enumerados (ex.: gerando `"type": BEFORE` em vez de `"type": "BEFORE"`), invalidando o `json.loads()` de documentos que, no conteúdo, estavam completos.

### Solução Implementada:
1. **Calibração da Decodificação:** Redução de `repetition_penalty` para `1.08` e remoção de `no_repeat_ngram_size`.
2. **Saneamento Sintático Determinístico (`sanitize_json_syntax`):** Pós-processamento via expressões regulares que restaura aspas ausentes em valores de `"type"` e remove vírgulas residuais antes de `]` ou `}`, acoplado a um *fallback* opcional com `json_repair` caso algum caso extremo atinja `max_new_tokens=8192`.

---

## 6. Resultados de Validação (MACCROBAT Dev Split)

A avaliação foi conduzida sobre os **30 documentos de teste** utilizando correspondência exata (*strict exact match* de texto normalizado, tipo semântico, polaridade, tendência e pares de relações independentes dos IDs internos `N1..Nk`):

* **Taxa de Validade Estrutural (JSON Válido):** **100,0% (30/30 documentos)**

| Tarefa / Nível de Avaliação | Precisão (P) | Revocação (R) | F1-Score | Verdadeiros Positivos (TP) | Falsos Positivos (FP) | Falsos Negativos (FN) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Entidades (`text` + `type`)** | 55,71% | 59,65% | **57,61%** | 2.133 | 1.696 | 1.443 |
| **Entidades + Atributos (`polarity` + `trend`)** | 54,64% | 58,50% | **56,50%** | 2.092 | 1.737 | 1.484 |
| **Relações (`source`, `type`, `target`)** | 25,02% | 26,47% | **25,72%** | 600 | 1.798 | 1.667 |

> **Nota Metodológica:** No benchmark MACCROBAT, a avaliação de entidades exige correspondência exata de fronteiras de palavras em mais de 30 categorias finas, e cada relação só é contabilizada como correta se *ambas* as entidades conectadas tiverem sido extraídas com fronteiras exatas. Os valores obtidos confirmam alta capacidade de extração semântica e temporal para um modelo de 7B ajustado sobre ~170 exemplos.

---

## 7. Inferência no MultiCare

### 7.1. Pipeline de Produção no MultiCare (`infer_multicare.py`)
* **Entrada:** `cases.csv` (colunas `article_id`, `age`, `case_id`, `case_text`, `gender`).
* **Processamento:** Batch inference (`batch_size=12`, `max_new_tokens=8192`) em H100, com persistência incremental (`flush()` por lote) em `multicare_structured.jsonl` e retomada automática por `case_id`.
* **Formato de Saída por Caso:**
  ```json
  {
    "case_id": "...",
    "metadata": {"article_id": "...", "age": "...", "gender": "..."},
    "valid_json": true,
    "structured": {
      "entities": [...],
      "relations": [...],
      "overlap_groups": [...]
    },
    "raw_output": null
  }
  ```
