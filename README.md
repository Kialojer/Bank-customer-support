# Bank Customer Support AI · LangGraph, FastAPI & LGPD Observability

**Kiarash Torabi** — projeto de portfólio educacional inspirado na arquitetura de
[AI-Telecom-Customer-Support](https://github.com/Kialojer/AI-Telecom-Customer-Support),
com **interface web interativa de 2 painéis (PT-BR / EN)**, memória multi-turno
com **UUID (`MemorySaver`)**, integração real com **`ChatOpenAI` (`langchain-openai`)**,
fallback determinístico e **observabilidade LGPD no LangSmith**.

Os produtos (CDB, LCI e LCA), perfis e taxas são **100% fictícios**. Não há acesso
a contas reais, execução de transações ou recomendação financeira personalizada.

## Principais Recursos

- **LangGraph Stateful + Memória Multi-turno (`MemorySaver`)**: cada sessão recebe
  um `thread_id` (UUID) preservando o histórico conversacional sem vazar estados
  de simulação ou handoff entre turnos.
- **ChatOpenAI (`langchain-openai`) + Local LLM + Fallback**: suporta OpenAI oficial
  (`OPENAI_API_KEY`) e servidores locais compatíveis via `OPENAI_BASE_URL`
  (Ollama, vLLM). Sem chave ou em falha de rede, mantém fallback determinístico.
- **UI Interativa de 2 Painéis (PT-BR / EN)**:
  - **Esquerda**: seletor de perfil investidor (com consentimento LGPD), simulador
    de cenário (CDB/LCI/LCA, valor, dias, premissa de IR, liquidez diária), chat
    com detecção de setor e cartão de **Upsell «Primeiro Cuidar, Depois Ofertar»**.
  - **Direita**: esquemático SVG animado ao vivo dos nós do LangGraph + trilha de
    execução (`trace_nodes`), latência e metadados da sessão.
- **Observabilidade de Produção & LGPD no LangSmith**:
  - Mascaramento automático de PII (`create_anonymizer`) para `<CPF>`, `<EMAIL>` e `<PHONE>`.
  - Tags (`bank-support`, `env:prod|dev`, `lang:pt|en`, `lgpd:masked`) e Metadata
    (`customer_tier`, `opt_in_marketing`, `prompt_version`, `router_mode`, `product_id`).
  - `wait_for_all_tracers()` + `flush()` síncrono para ambientes Vercel Serverless.
  - Endpoint diagnóstico seguro `GET /api/observability` (sem expor segredos).

## Estrutura do Projeto

| Arquivo | Finalidade |
| --- | --- |
| [main.py](main.py) | API FastAPI (`/`, `/health`, `/products`, `/api/customers`, `/api/chat`, `/api/observability`, `/webhook/demo`) |
| [graph.py](graph.py) | Workflow LangGraph, `MemorySaver` (UUID), roteamento, upsell care-first e tracer LGPD no LangSmith |
| [llm.py](llm.py) | Adaptador `ChatOpenAI` com suporte a `OPENAI_BASE_URL` e fallback determinístico |
| [products.py](products.py) | Catálogo fictício CDB/LCI/LCA, perfis demo e calculadora financeira determinística |
| [static/index.html](static/index.html) | Interface interativa bilíngue (PT-BR / EN) de 2 painéis com grafo SVG ao vivo |
| [vercel.json](vercel.json) | Configuração de deploy serverless na Vercel |
| [test.py](test.py) | Runner CLI multi-turno para testes manuais com OpenAI e LangSmith |
| [tests/test_integration.py](tests/test_integration.py) | Suíte com **25 testes de integração** (FastAPI + LangGraph + LLM + LGPD + LangSmith) |
| [.github/workflows/tests.yml](.github/workflows/tests.yml) | CI automatizado no GitHub Actions (Python 3.11 e 3.13) |

## Executar Localmente

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
# Edite .env com suas chaves OPENAI_API_KEY e LANGSMITH_API_KEY (opcional)
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Acesse **http://127.0.0.1:8000** para abrir o estúdio interativo de 2 painéis, ou
**http://127.0.0.1:8000/docs** para o Swagger da API.

### Teste manual multi-turno

```powershell
.\.venv\Scripts\python.exe test.py
```

### Rodar os 25 testes de integração

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
