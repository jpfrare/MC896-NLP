# Simulador de Pacientes Virtuais (`src/app/`)

**Simulador de Pacientes Virtuais fundamentado em Grafo de Conhecimento (KG)**, projetado para funcionar mesmo antes da definição final do formato de saída ou dos atributos extras dos pipelines de extração.

## Arquitetura (agnóstica ao formato)

Apenas `(id, type, text)` nos nós e `(source, target, relation)` nas arestas são obrigatórios. Todos os campos extras (`evidence`, `value`, `unit`, `cui`, `polarity`, etc.) são opcionais e armazenados automaticamente em `attrs`.

| Arquivo | Responsabilidade |
|---|---|
| `models.py` | Dataclasses internas `KGNode`, `KGEdge` e `CaseGraph`, protegendo a aplicação de mudanças no esquema de entrada. |
| `loader.py` | Camada adaptadora que converte `mock_cases.json`, pastas `nodes.csv` + `edges.csv` de pipelines ou JSON no estilo `gold_v2` em objetos `CaseGraph`, integrados com `cases.csv` e `metadata.csv` do MultiCaRe. |
| `simulator.py` | Máquina de estados determinística (`start_simulation`, desbloqueio progressivo de sintomas na entrevista, `order_procedure`, `submit_assessment`), geração de exames distratores (*decoys*) e montagem de contexto sem *spoilers*. |
| `llm_agent.py` | Wrapper para o chat do paciente e preceptor clínico com **Modo Offline** determinístico + suporte REST sem dependências extras para OpenAI/Ollama/Gemini (incluindo teste de conexão e descoberta de modelos). |
| `viz.py` | Renderizador interativo HTML/SVG autocontido para visualização progressiva do KG (funciona offline; ponto de troca simples caso queiram plugar a visualização da branch `ana` do P2). |
| `app.py` | Interface Streamlit com visualização progressiva do grafo, solicitação de exames com distratores, entrevista com o paciente, avaliação final e revelação do artigo original no PubMed. |
| `mock_cases.json` | 3 grafos realistas baseados em casos do split `dev` (`PMC11783470_01`, `PMC11723754_01`, `PMC4310058_01`) para testes imediatos. |

## Executando a Aplicação

Instale as dependências (incluindo `streamlit` listado em `requirements.txt`):

```bash
uv pip install -r requirements.txt
streamlit run src/app/app.py
```

## Executando os Testes Unitários

```bash
python3 -m unittest src/app/test_app.py -v
```

## Adaptando ao Formato Final do Grupo

Quando o grupo definir o formato final dos arquivos ou os atributos extras do grafo:
1. Abra `src/app/loader.py`.
2. Adicione ou ajuste uma função leitora (~20 linhas) que mapeie os nós e arestas para `KGNode(id, type, text, attrs)` e `KGEdge(source, target, relation, attrs)`.
3. Nada em `simulator.py`, `viz.py`, `llm_agent.py` ou `app.py` precisa ser alterado.
