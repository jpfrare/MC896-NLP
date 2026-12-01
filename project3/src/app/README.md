# Simulador de Pacientes Virtuais 

O **Simulador de Pacientes Virtuais fundamentado em Grafo de Conhecimento (KG)** é uma aplicação clínica interativa na qual estudantes de medicina investigam casos clínicos reais (oriundos da base MultiCaRe) por meio de anamnese em linguagem natural e solicitação de exames diagnósticos, culminando na formulação de diagnóstico, proposta terapêutica e *debriefing* automatizado. Toda a arquitetura foi projetada para ser **agnóstica ao formato de extração**: apenas a tripla `(id, type, text)` nos nós e `(source, target, relation)` nas arestas são exigidas como contrato mínimo, enquanto atributos complementares (`evidence`, `value`, `unit`, `cui`, `norm`, `polarity`, `trend`, `score`, `raw_type`) são preservados dinamicamente em dicionários `attrs`.

```
Fontes Brutas (JSON, JSONL, CSVs, MACCROBAT, BioMistral)
        │
        ▼
   [ loader.py ] ──► Junção com metadados MultiCaRe (cases.csv + metadata.csv)
        │
        ├──► Se esquema MACCROBAT detectado ──► [ consolidate.py ] (9 etapas de limpeza e síntese)
        │
        ▼
   [ models.py ] (CaseGraph: KGNode + KGEdge)
        │
        ▼
 [ simulator.py ] ──► Máquina de estados sem spoilers + geração de distratores (decoys)
        │
        ├──► [ llm_agent.py ] (Modo Offline determinístico ou REST OpenAI / Ollama / Gemini)
        └──► [ viz.py ] + [ app.py ] (Interface Streamlit + Grafo SVG interativo progressivo)

```

---

## Visão Geral dos Módulos

| Arquivo | Papel na Arquitetura |
| --- | --- |
| `models.py` | Estruturas de dados internas (`KGNode`, `KGEdge`, `CaseGraph`), vocabulário canônico de tipos e métodos de inspeção e jogabilidade.|
| `consolidate.py` | Pipeline heurístico e estrutural em 9 etapas que converte extrações granulares no padrão MACCROBAT/BioMistral em grafos clínicos compactos e coerentes.|
| `loader.py` | Camada adaptadora multiformato (JSON, JSONL, CSV pareado, CSV de triplas) com detecção automática de fontes e junção com metadados do MultiCaRe.|
| `simulator.py` | Máquina de estados determinística da simulação clínica, controle de desbloqueio progressivo, amostragem de exames distratores (*decoys*) e cálculo de métricas.|
| `llm_agent.py` | Cliente leve sem SDKs externos para entrevista com o paciente e *feedback* de preceptor clínico, operando em modo *offline* ou via REST (OpenAI, Ollama, Gemini).|
| `viz.py` | Renderizador HTML5/SVG/JS autocontido que desenha o grafo em camadas semânticas com suporte a *drag*, *pan*, *zoom* e auditoria de nós/arestas.|
| `app.py` | Aplicação web Streamlit que integra seleção de fontes, configuração de LLMs, solicitação de exames, chat clínico, avaliação final e revelação do artigo original.|
| `mock_cases.json` | Conjunto de 3 casos clínicos curados manualmente a partir do *split* `dev` para validação imediata sem necessidade de pipeline externo.|
| `input_example.json` | Exemplo de payload bruto no esquema MACCROBAT (`entities`, `relations`, `overlap_groups`) utilizado para demonstrar e testar a consolidação.|

---

## Relatório Detalhado dos Módulos

### 1. `models.py` — Estruturas Internas e Contrato Canônico

O arquivo `models.py` define a espinha dorsal de dados da aplicação por meio das *dataclasses* `KGNode`, `KGEdge` e `CaseGraph`, blindando a interface e a lógica de simulação contra variações nos esquemas produzidos pelos diferentes extratores de PLN. O módulo estabelece o vocabulário fechado de 10 tipos canônicos de nós (`NODE_TYPES`: `PATIENT`, `SYMPTOM`, `DIAGNOSIS`, `FINDING`, `PROCEDURE`, `MEDICATION`, `VALUE`, `TREATMENT`, `HISTORY`, `CONTEXT`) e 12 tipos canônicos de arestas dirigidas (`RELATION_TYPES`: `HAS_SYMPTOM`, `UNDERWENT_PROCEDURE`, `SUPPORTS`, `TREATED_BY`, `HAS_VALUE`, `MODIFY`, `SUB_PROCEDURE`, `OVERLAP`, `BEFORE`, `AFTER`, `IDENTICAL`, `CAUSE`), além do dicionário `_TREND_LABELS` que traduz marcadores de evolução temporal (`INCREASE`/`INC` $\rightarrow$ `"increasing"`, `DECREASE`/`DEC` $\rightarrow$ `"decreasing"`, `STAY` $\rightarrow$ `"stable"`). Na classe `KGNode`, o método `display_text()` recompõe dinamicamente uma descrição legível para a interface ao prefixar a duração armazenada em `attrs["duration"]` e anexar entre parênteses modificadores qualitativos (`modifiers`), medições (`values` ou `value` + `unit`) e tendências (`trend`), evitando duplicações textuais. Já `CaseGraph` centraliza consultas topológicas (`nodes_of_type`, `outgoing`, `incoming`), estatísticas estruturais (`summary_stats`) e o critério de jogabilidade (`is_playable`), que exige a presença simultânea de pelo menos um sintoma positivo, um procedimento diagnóstico e um diagnóstico positivo (descartando polaridades negativas como `NEG`, `NEGATIVE`, `ABSENT` e `DENIED`).

---

### 2. `consolidate.py` — Consolidação de Grafos MACCROBAT e Saídas de LLMs

O módulo `consolidate.py` resolve um problema estrutural crítico na integração de modelos treinados sobre o esquema **MACCROBAT** (como o BioMistral-7B utilizado no projeto): enquanto o simulador espera nós clínicos autocontidos ligados por relações semânticas diretas (`HAS_SYMPTOM`, `UNDERWENT_PROCEDURE`, `SUPPORTS`, `TREATED_BY`), o esquema MACCROBAT fragmenta cada conceito médico em múltiplos *spans* linguísticos granulares — separando localização anatômica (`BIOLOGICAL_STRUCTURE`), qualificadores (`DETAILED_DESCRIPTION`, `SEVERITY`), medidas (`LAB_VALUE`, `DOSAGE`), expressões temporais (`DURATION`, `FREQUENCY`), eventos narrativos (`CLINICAL_EVENT`) e pronomes anafóricos (`COREFERENCE`) conectados por arestas como `MODIFY`, `IDENTICAL`, `OVERLAP`, `BEFORE` e `AFTER`. Para evitar interferência em grafos já curados, a função de entrada `is_maccrobat_graph(graph)` inspeciona o grafo e ativa o pipeline exclusivamente quando encontra algum nó cujo atributo `attrs["raw_type"]` pertença ao conjunto `_MACCROBAT_RAW_TYPES` ou quando detecta arestas do tipo `MODIFY` ou `IDENTICAL`; caso contrário, o grafo atravessa o carregador sem alterações.

#### Dicionários, Conjuntos e Expressões Regulares de Controle

Para executar a normalização de forma determinística e sem dependências externas, o módulo define um conjunto abrangente de estruturas léxicas, hierarquias de prioridade e padrões regulares:

* **`_MACCROBAT_RAW_TYPES` (conjunto de 9 rótulos):** `SIGN_SYMPTOM`, `DIAGNOSTIC_PROCEDURE`, `THERAPEUTIC_PROCEDURE`, `DISEASE_DISORDER`, `BIOLOGICAL_STRUCTURE`, `DETAILED_DESCRIPTION`, `CLINICAL_EVENT`, `LAB_VALUE` e `COREFERENCE`. Atua como assinatura de detecção do formato MACCROBAT.


* **`_FOLDABLE_RAW_TYPES` (conjunto de 22 rótulos absorvíveis):** reúne modificadores anatômicos, descritivos, temporais e quantitativos (`BIOLOGICAL_STRUCTURE`, `DETAILED_DESCRIPTION`, `LAB_VALUE`, `DOSAGE`, `SEVERITY`, `DURATION`, `FREQUENCY`, `QUANTITATIVE_CONCEPT`, `QUALITATIVE_CONCEPT`, `DISTANCE`, `VOLUME`, `MASS`, `HEIGHT`, `WEIGHT`, `AREA`, `ADMINISTRATION`, `SHAPE`, `COLOR`, `TEXTURE`, `DATE`, `TIME`, `LENS_POWER`). A função auxiliar `_is_foldable(node)` autoriza a absorção de qualquer nó tipado como `CONTEXT`/`VALUE` ou cujo `raw_type` esteja nesse conjunto.


* **`_DURATION_RAW_TYPES` e `_VALUE_RAW_TYPES` (conjuntos de roteamento de atributos):** `_DURATION_RAW_TYPES` (`{"DURATION", "FREQUENCY"}`) direciona *spans* temporais para `tgt.attrs["duration"]` (ou `modifiers` caso já exista duração); `_VALUE_RAW_TYPES` (10 tipos numéricos/mensuráveis: `LAB_VALUE`, `DOSAGE`, `DISTANCE`, `VOLUME`, `MASS`, `HEIGHT`, `WEIGHT`, `AREA`, `QUANTITATIVE_CONCEPT`, `LENS_POWER`) direciona medições para `tgt.attrs["values"]`, enquanto os demais modificadores absorvidos são armazenados em `tgt.attrs["modifiers"]`.


* **`_STOP_CONTEXT_RAW_TYPES` (conjunto de 11 rótulos de andaime narrativo):** `CLINICAL_EVENT`, `NONBIOLOGICAL_LOCATION`, `DATE`, `TIME`, `ACTIVITY`, `OUTCOME`, `OTHER_EVENT`, `OTHER_ENTITY`, `NONBIOLOGICAL_SUBJECT`, `FAMILY` e `COREFERENCE`. Nós residuais dessas categorias são descartados após o dobramento (*folding*) para não poluir o grafo clínico.


* **`_TYPE_PRIORITY` (dicionário de hierarquia clínica de `0` a `9`):** atribui pesos decrescentes às classes canônicas (`PATIENT: 9`, `DIAGNOSIS: 8`, `TREATMENT: 7`, `MEDICATION: 6`, `PROCEDURE: 5`, `FINDING: 4`, `SYMPTOM: 3`, `HISTORY: 2`, `VALUE: 1`, `CONTEXT: 0`), orientando tanto a escolha do nó sobrevivente na fusão de correferências quanto a quebra determinística de ciclos em arestas `MODIFY`.


* **`_PATIENT_PART_ORDER` e `_PATIENT_STOPWORDS`:** `_PATIENT_PART_ORDER` (`{"AGE": 0, "SEX": 1, "PERSONAL_BACKGROUND": 2, "OCCUPATION": 3, "SUBJECT": 4, "PATIENT": 5}`) ordena os fragmentos demográficos na montagem do rótulo do paciente, enquanto `_PATIENT_STOPWORDS` (16 termos genéricos ou referentes a terceiros, como `"he"`, `"she"`, `"patient"`, `"the patient"`, `"parents"`, `"mother"`, `"husband"`, `"sister"`, `"outside surgeon"`, `"assigned staff nurse"`, `"control"`) impede que pronomes vazios ou familiares sejam incorporados à identidade do paciente.


* **`_FINDING_PATTERNS` (expressão regular compilada com mais de 60 radicais clínicos):** identifica termos morfológicos, radiológicos, laboratoriais e de exame físico objetivo (como `lesion`, `mass`, `cyst`, `nodule`, `tumor`, `stricture`, `effusion`, `necrosis`, `echotexture`, `hypertrophy`, `hemorrhage`, `leucocytosis`, `anemia`, `tachycardia`, `hypotension`), separando achados objetivos de sintomas subjetivos relatados pelo paciente.


* **`_OUTCOME_NOISE` (expressão regular compilada de desfecho pós-operatório):** captura frases de evolução e alta hospitalar que o MACCROBAT anota erroneamente como `Sign_symptom` (como `doing well`, `complete resolution`, `well-tolerated`, `improvement`, `recurrence`, `no symptoms`, `asymptomatic`, `healthy`, `recovery`, `complications`, `could take feeds`, `sedated`, `awake`) para removê-las da simulação.


* **`_GENERIC_TREATMENT_STEPS` (conjunto de 18 verbos/substantivos cirúrgicos genéricos):** reúne ações intraoperatórias de baixo nível (`mobilised`, `dissected`, `removed`, `closed`, `incised`, `drained`, `excised`, `patched`, `sewn`, `inserted`, `treated`, `management`, `intervention`, `treatment`, `surgery`, `procedure`) que são podadas sempre que existir um procedimento terapêutico concreto no caso.



#### Pipeline de Execução em 9 Etapas (`consolidate_maccrobat_graph`)

Quando acionada, a função `consolidate_maccrobat_graph(graph)` clona os nós e arestas originais e executa nove transformações sequenciais sobre o grafo:

1. **Colapso Canônico dos Nós `PATIENT`:** Filtra todos os nós `PATIENT` descartando aqueles presentes em `_PATIENT_STOPWORDS`, ordena os descritores válidos pela chave composta `(_PATIENT_PART_ORDER, _node_order)` — onde `_node_order` extrai o sufixo numérico do identificador (ex.: `N2` $\rightarrow$ `2`) — e concatena os textos únicos em um único nó `PATIENT` canônico, registrando o mapeamento dos IDs absorvidos no dicionário `remap`. Caso existam apenas *stopwords*, todos os nós `PATIENT` são removidos para que a camada de simulação utilize os metadados demográficos do MultiCaRe.


2. **Fusão Segura de Correferências (`IDENTICAL`):** Percorre as arestas `IDENTICAL` resolvendo as pontas via `remap` (com proteção contra ciclos) e aplica uma regra estrita de compatibilidade semântica: dois nós só podem ser fundidos se tiverem exatamente o mesmo `type` canônico ou se um deles tiver `raw_type == "COREFERENCE"` e o outro não for `PROCEDURE` (impedindo erros comuns de extração como fundir `"chest CT"` com `"bilateral pulmonary embolism"`). O nó vencedor é eleito por `(_TYPE_PRIORITY, len(text))`, incorpora o texto do nó absorvido em `attrs["aliases"]` e herda seus `overlap_groups`.


3. **Reconexão de Arestas, Reparo Temporal e Quebra de 2-Ciclos:** Reconstrói as arestas não-`IDENTICAL` aplicando `remap` e descartando auto-laços. Em seguida, corrige vazamentos de anotação temporal convertendo arestas `AFTER` ou `BEFORE` em `MODIFY` sempre que a origem pertencer a `_DURATION_RAW_TYPES` e o destino for uma entidade clínica (`SYMPTOM`, `FINDING`, `DIAGNOSIS`, `HISTORY`, `TREATMENT`, `MEDICATION`), como ocorre em `"3-day" --AFTER--> "pain"`. Para evitar travamentos na etapa seguinte, ciclos simétricos de tamanho 2 (`A --MODIFY--> B` e `B --MODIFY--> A`) são quebrados deterministicamente mantendo como destino o nó de maior `(_TYPE_PRIORITY, _node_order)`.


4. **Dobramento Iterativo *Bottom-Up* de Cadeias `MODIFY`:** Executa até 8 passagens topológicas para resolver cadeias encadeadas de modificadores (por exemplo, `N7 -> N6 -> N5 -> N4 -> N8`). Em cada iteração, calcula o grau de entrada (`in_deg`) dos nós ativos nas arestas `MODIFY`; sempre que um nó origem satisfaz `_is_foldable(src)` e possui `in_deg[src] == 0` (ou seja, é uma folha da árvore de modificação), seu texto e quaisquer atributos já acumulados (`duration`, `modifiers`, `values`) são propagados para `tgt.attrs` e `src` é marcado em `absorbed`. Após o laço principal, uma passagem final de salto único absorve nós dobráveis remanescentes ligados a nós não dobráveis (resolvendo ciclos maiores que 2), removendo todos os nós absorvidos do grafo.


5. **Poda de Andaimes Narrativos e Ruído de Desfecho:** Remove todos os nós residuais tipados como `CONTEXT` ou `VALUE`, qualquer nó cujo `raw_type` pertença a `_STOP_CONTEXT_RAW_TYPES` e qualquer `SYMPTOM` cujo texto case com a expressão regular `_OUTCOME_NOISE`.


6. **Reclassificação de Sinais Objetivos (`SYMPTOM` $\rightarrow$ `FINDING`):** Identifica o índice do primeiro procedimento diagnóstico (`first_proc_order`) e os grupos de sobreposição (`overlap_groups`) que contêm ao menos um `PROCEDURE` ou `TREATMENT`. Um nó originalmente classificado como `SYMPTOM` é promovido a `FINDING` se satisfizer qualquer um dos critérios: corresponder a `_FINDING_PATTERNS`, compartilhar um `overlap_group` com um procedimento/tratamento ou surgir textualmente após `first_proc_order` (preservando como `SYMPTOM` apenas queixas de apresentação anteriores ao primeiro exame que não tenham aparência morfológica/laboratorial de achado).


7. **Poda de Micro-Etapas Cirúrgicas Genéricas:** Verifica se existem nós `TREATMENT` concretos (fora de `_GENERIC_TREATMENT_STEPS`); em caso afirmativo, elimina os nós `TREATMENT` genéricos para evitar poluição no plano terapêutico de referência.


8. **Deduplicação Semântica de Nós Repetidos:** Ordena os nós sobreviventes por `_node_order` e os agrupa pela chave canônica `(type, text.lower().strip(), polarity.upper())`. Esse passo neutraliza *loops* de repetição típicos de modelos generativos (como o BioMistral-7B) e menções redundantes ao longo do relato clínico, consolidando `modifiers`, `values`, `duration` e `overlap_groups` na primeira ocorrência do conceito.


9. **Síntese de Arestas Clínicas Padronizadas:** Descarta as relações ruidosas originais (`OVERLAP`, `BEFORE`, `AFTER`, `CAUSE`) e sintetiza um grafo clínico limpo e navegável: preserva arestas `SUB_PROCEDURE` reendereçadas; liga `PATIENT` $\rightarrow$ `SYMPTOM`/`HISTORY` (não negados) via `HAS_SYMPTOM` e `PATIENT` $\rightarrow$ `PROCEDURE` via `UNDERWENT_PROCEDURE`; conecta `PROCEDURE` $\rightarrow$ `FINDING` via `SUPPORTS` priorizando o procedimento mais antigo dentro do mesmo `overlap_group` e aplicando um *fallback* posicional para o procedimento imediatamente anterior (`_node_order(pid) < _node_order(fid)`); liga `FINDING`/`PROCEDURE` $\rightarrow$ `DIAGNOSIS` positivo via `SUPPORTS` (por `overlap_group` ou pelo último achado anterior ao diagnóstico); e, por fim, conecta o diagnóstico positivo principal (`max` por `_node_order`) a todos os nós `TREATMENT` e `MEDICATION` não negados por meio de `TREATED_BY`.



---

### 3. `loader.py` — Camada Adaptadora Multiformato e Integração MultiCaRe

O arquivo `loader.py` atua como porta de entrada universal para os grafos clínicos, traduzindo cinco famílias de formatos distintos para o dicionário padronizado `dict[str, CaseGraph]` e enriquecendo cada caso com os metadados clínicos e bibliográficos do MultiCaRe. Para uniformizar taxonomias heterogêneas de Reconhecimento de Entidades Nomeadas (NER), o módulo emprega o dicionário `_TYPE_ALIASES` — que mapeia mais de 40 rótulos específicos (como `SIGN_SYMPTOM`, `DISEASE_DISORDER`, `DIAGNOSTIC_PROCEDURE`, `THERAPEUTIC_PROCEDURE`, `LAB_VALUE`, `DOSAGE`, `BIOLOGICAL_STRUCTURE`, `CLINICAL_EVENT`) para os 10 tipos canônicos de `NODE_TYPES`, preservando o rótulo original em `attrs["raw_type"]` — enquanto `_normalize_node` e `_normalize_edge` aceitam múltiplas convenções de colunas (`node_id`/`id`, `text`/`mention`/`name`, `source_id`/`source`/`from`, `relation`/`type`/`rel`). Sempre que um caso é instanciado em `_case_from_dict`, o carregador indexa eventuais `overlap_groups` nos atributos dos nós e invoca automaticamente `consolidate_maccrobat_graph` caso `is_maccrobat_graph` retorne `True`. Paralelamente, `load_multicare_metadata()` lê `data/raw/multiCare/metadata.csv` e `cases.csv` (fazendo *parsing* de listas serializadas via `ast.literal_eval`) para anexar idade, sexo, texto original do caso, título, periódico, ano, DOI, link do PubMed e termos MeSH a cada `CaseGraph`. O módulo oferece carregadores dedicados para payloads JSON (`load_from_json_payload`, suportando caso único, listas, `{cases: [...]}`, dicionários indexados por `case_id` e objetos aninhados em `structured` ou `output`), arquivos JSONL (`load_from_jsonl`), pastas com pares `nodes.csv` + `edges.csv` (`load_from_csv_folder`), CSVs de triplas (`load_from_triplet_csv` e `load_from_triplet_folder`, filtrando `NOT_ENTITY` e `NO_RELATION`), além de auto-detecção de formato (`load_graphs_from_path`) e descoberta automática de fontes disponíveis em `data/processed/graphs/` (`discover_graph_sources`).

---

### 4. `simulator.py` — Máquina de Estados Clínica, Distratores e Avaliação

O módulo `simulator.py` implementa toda a lógica determinística da simulação clínica sem depender de modelos de linguagem para controlar regras de negócio ou impedir vazamentos de resposta (*spoilers*). A função `build_case_bundle` recebe um `CaseGraph` e utiliza um gerador pseudoaleatório semeado pelo hash SHA-256 do `case_id` (`_seed_for_case`) para garantir reprodutibilidade por caso. Na preparação do cenário (`CaseBundle`), o simulador revela inicialmente apenas o nó `PATIENT` (formatado por `_format_patient_label` a partir dos descritores demográficos ou dos metadados do MultiCaRe), nós de `CONTEXT` não diagnósticos de apresentação inicial (`CLINICAL_EVENT`, `NONBIOLOGICAL_LOCATION`, `DATE`, `TIME`) e **apenas o primeiro** sintoma positivo com seus modificadores anexados; todos os sintomas positivos secundários e itens de `HISTORY` são ocultados em `hidden_symptom_ids` para serem descobertos durante a anamnese, enquanto itens com polaridade negativa (`_is_negated`) são registrados em `denied_items`. Os procedimentos diagnósticos (`PROCEDURE`, excluindo alvos exclusivos de `TREATED_BY`) têm seus rótulos capitalizados por `_normalize_procedure_label` — que consulta o conjunto `_KEEP_UPPER` para preservar siglas médicas como `CBC`, `ECG`, `MRI`, `CT`, `EGD` e `EUS-FNA` — e são misturados em `order_menu` a 4 exames distratores (*decoys*) amostrados de outros casos carregados ou do banco reserva `_FALLBACK_DECOYS`. Durante a partida, `order_procedure` desbloqueia o nó do exame, seus achados (`FINDING`), valores (`VALUE`), subprocedimentos (`SUB_PROCEDURE`) e citações de evidência; `match_symptom_candidates` e `unlock_symptoms` revelam sintomas ocultos durante o chat mediante correspondência léxica, expansão de sinônimos clínicos (`_INTERVIEW_SYNONYMS`, como `pale` $\leftrightarrow$ `pallor` e `vitals` $\leftrightarrow$ `hypotension`/`tachypnea`) ou perguntas amplas de revisão de sistemas (`_BROAD_HISTORY_PHRASES`); `get_unlocked_context` filtra estritamente nós de diagnóstico e tratamento antes de enviar fatos ao agente conversacional; e `submit_assessment` calcula a pontuação de diagnóstico e tratamento via combinação ponderada de *recall* e similaridade de Jaccard (`0.6 * recall + 0.4 * jaccard`, ou `1.0` em correspondência exata de substring), apura a cobertura de achados-chave (`findings_coverage`) e rotula cada nó do grafo (`target_diagnosis`, `target_treatment`, `discovered`, `missed`) para o *debriefing* visual.

---

### 5. `llm_agent.py` — Agente Conversacional Grounded e Preceptor Clínico

O arquivo `llm_agent.py` encapsula a comunicação com modelos de linguagem utilizando exclusivamente a biblioteca padrão do Python (`urllib.request`, `urllib.parse`, `json`), eliminando dependências de SDKs externos e oferecendo suporte nativo a três modos de operação: `offline`, `openai` (compatível com a API OpenAI, Ollama, Groq e OpenRouter) e `gemini` (API REST `generateContent` do Google Gemini). A função `_resolve_credentials` obtém chaves de API, URLs base e modelos padrão (`gpt-4o-mini` e `gemini-2.5-flash`) a partir da interface ou das variáveis de ambiente (`OPENAI_API_KEY`, `OPENAI_BASE_URL`, `GEMINI_API_KEY`), enquanto `list_available_models` consulta dinamicamente os endpoints `/models` e `test_connection` executa uma verificação ativa de conectividade (`"Ping"` $\rightarrow$ `"OK"`) antes do início da consulta. Na condução da entrevista clínica (`answer_patient_question`), o modo `offline` aciona `_offline_patient_reply` e `match_symptom_candidates` para responder deterministicamente com base nos fatos desbloqueados sem nunca revelar o diagnóstico; já nos modos `openai` e `gemini`, o modelo recebe o JSON `unlocked_facts` e a lista `hidden_symptoms_available_on_interview` sob instruções rígidas que proíbem especular diagnósticos ou inventar exames, exigindo como saída um JSON estruturado (`{"reply": "...", "reveal_symptom_ids": [...]}`) validado por `_parse_patient_json` (com *fallback* automático para o modo determinístico em caso de falha de rede ou formatação). Ao término do caso, `generate_preceptor_feedback` compara as hipóteses do estudante com o gabarito do grafo e gera um resumo pedagógico apontando acertos, lacunas na investigação e exames essenciais não solicitados.

---

### 6. `viz.py` — Renderizador SVG Interativo Autocontido

O módulo `viz.py` fornece uma visualização gráfica interativa e totalmente *offline* do Grafo de Conhecimento por meio de HTML5, CSS e SVG/JavaScript embutidos diretamente em um componente Streamlit (`components.v1.html`), mantendo uma fronteira limpa (`render_graph_html`) que permite substituir facilmente o motor gráfico caso desejado. A função `build_render_payload` filtra os nós visíveis (`unlocked_ids` durante a investigação ou todos os nós quando `reveal_all=True`) e os organiza em cinco colunas semânticas horizontais definidas por `_LAYER_ORDER`: Coluna 0 (`PATIENT` e `CONTEXT` em `x=95`), Coluna 1 (`SYMPTOM` e `HISTORY` em `x=270`), Coluna 2 (`PROCEDURE` em `x=470`), Coluna 3 (`FINDING` e `VALUE` em `x=660`) e Coluna 4 (`DIAGNOSIS`, `MEDICATION` e `TREATMENT` em `x=850`), aplicando a paleta de cores `NODE_COLORS`. No modo de *debriefing* pós-submissão, nós e arestas não descobertos pelo estudante (`status == "missed"`) são renderizados com opacidade reduzida (`0.35`) e traço tracejado (`stroke-dasharray`), enquanto o diagnóstico e os tratamentos alvo recebem bordas destacadas (`stroke-width="3"`). O código JavaScript embutido desenha arestas dirigidas em curvas de Bézier quadráticas com setas e rótulos relacionais, suportando arraste individual de nós (*drag*), movimentação panorâmica (*pan*), ampliação via roda do mouse (*zoom* entre `0.45x` e `2.5x`) e um painel inspetor inferior que exibe tipos, status e todos os atributos extras (`attrs`) ao clicar sobre qualquer nó ou aresta.

---

### 7. `app.py` — Interface Web Interativa (Streamlit)

O arquivo `app.py` orquestra toda a experiência do usuário em uma interface Streamlit de largura total (`layout="wide"`), gerenciando o ciclo de vida da sessão em `st.session_state` (`_ensure_session`) e carregando os metadados do MultiCaRe uma única vez via `@st.cache_data` (`_cached_metadata`). Na barra lateral (*sidebar*), o usuário escolhe a fonte de dados a partir das opções descobertas por `loader.discover_graph_sources()` ou realiza *upload* direto de um arquivo JSON ou de um par `nodes.csv` + `edges.csv`, podendo filtrar apenas casos completos (`Only show playable cases` baseado em `graph.is_playable()`), configurar o provedor de LLM com teste de conexão e seleção dinâmica de modelos descobertos, acompanhar contadores de nós desbloqueados e exames desnecessários, ou reiniciar o caso (`Reset Case`). A área principal divide-se em duas colunas: à esquerda, apresenta o cartão do paciente (queixa principal, sintomas descobertos na entrevista e contador de sintomas ocultos restantes), o menu de solicitação de exames com exibição imediata dos achados e evidências textuais, o histórico e campo de entrada do chat com o paciente (`st.chat_input`) e o formulário de avaliação final (`Suspected Diagnosis` e `Proposed Treatment`), que após o envio exibe as métricas de desempenho, o *feedback* do preceptor e um painel expansível com o relato clínico completo, termos MeSH e link direto para o artigo no PubMed. À direita, exibe em tempo real o grafo progressivo (ou o grafo completo de *debriefing*) via `viz.render_graph_html`, acompanhado por dois painéis expansíveis de auditoria: o registro cronológico de exames solicitados (`Unlocked Findings & Workup Log`) e o inspetor bruto de esquema e atributos JSON (`Graph Schema & Attributes Inspector`).

---

### 8. `mock_cases.json` e `input_example.json` — Bases de Demonstração e Teste

O arquivo `mock_cases.json` reúne três casos clínicos completos e curados manualmente a partir do subconjunto `dev` do MultiCaRe (`PMC11783470_01`, referente a uma paciente de 22 anos com adenoma de glândulas oxínticas; `PMC11723754_01`, referente a um lactente de 7 meses com septicemia e choque séptico secundários a úlcera sacral grau III; e `PMC4310058_01`, referente a um adolescente de 16 anos com lesão fibro-óssea benigna no osso parietal direito), estruturados no formato interno canônico (`nodes` e `edges` com atributos `cui`, `norm`, `polarity`, `value`, `unit` e `evidence`) para permitir testes imediatos sem passar pela etapa de consolidação. Em contrapartida, o arquivo `input_example.json` exemplifica uma extração bruta no esquema MACCROBAT (`entities`, `relations` e `overlap_groups`), contendo entidades granulares como `Sex`, `Clinical_event`, `Nonbiological_location`, `Sign_symptom`, `Diagnostic_procedure`, `Disease_disorder`, `Medication` e `Dosage`, anotações de polaridade (`polarity: "NEG"`) e tendência (`trend: "INCREASE"`), além de ruídos típicos de extração automática — como uma aresta `IDENTICAL` espúria entre `N8` (`"bilateral pulmonary embolism"`) e `N7` (`"chest CT"`) e uma aresta `MODIFY` de `N10` (`"60 mg twice daily"`) para `N9` (`"enoxaparin"`) — servindo como caso de referência na interface para validar o comportamento do `consolidate.py`.

---

## Instalação e Execução

1. **Instale as dependências do projeto** (incluindo `streamlit` listado em `requirements.txt`):

```bash
uv pip install -r requirements.txt
```

2. **Execute a aplicação a partir da raiz do projeto (`project3`)**:

```bash
streamlit run src/app/app.py
```

3. **Configuração opcional de provedores LLM (via interface ou variáveis de ambiente):**
* **OpenAI / Compatíveis (Ollama, Groq, OpenRouter):** defina `OPENAI_API_KEY` (e opcionalmente `OPENAI_BASE_URL`, ex.: `http://localhost:11434/v1` para Ollama local).


* **Google Gemini:** defina `GEMINI_API_KEY` ou insira a chave diretamente na barra lateral e clique em **Test Connection & Load Models**.


* **Modo Offline:** selecionado por padrão, não exige conexão com internet nem chaves de API.




4. **Diretórios de Dados Reconhecidos Automaticamente:**
* `data/raw/multiCare/cases.csv` e `metadata.csv`: utilizados para enriquecer os casos com dados demográficos, texto original e referências do PubMed.


* `data/processed/graphs/`: qualquer subpasta contendo `nodes.csv` + `edges.csv`, arquivos `{case_id}.csv` de triplas ou arquivos `.jsonl` será exibida automaticamente no seletor **Graph source** da barra lateral.