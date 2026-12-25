# Affinity Task Router

Roteia tarefas para workers com base em afinidade de capacidades
(tags): cada worker anuncia as tags que possui (ex: `{"gpu",
"regiao-us-east"}`), cada tarefa exige um subconjunto de tags, e o
roteador escolhe o worker elegivel (cujas tags cobrem as exigidas) com
menor carga atual.

## Funcionalidades

- `register_worker(worker_id, tags)` / `unregister_worker(worker_id)`:
  gerencia os workers do cluster e suas capacidades.
- `route_task(required_tags)`: escolhe o worker elegivel menos
  carregado, incrementando sua carga; levanta `NoEligibleWorkerError` se
  nenhum worker possuir todas as tags exigidas.
- `complete_task(worker_id)`: decrementa a carga do worker ao concluir
  uma tarefa.
- `load(worker_id)` / `eligible_worker_count(required_tags)`:
  introspeccao de carga e elegibilidade.

## Problema resolvido

Em um cluster heterogeneo, nem todo worker consegue executar qualquer
tarefa: uma tarefa de inferencia de machine learning pode exigir um
worker com GPU; uma tarefa que processa dados de clientes europeus pode
precisar, por exigencia de conformidade, rodar em um worker de uma
regiao especifica. Um balanceador de carga comum (round-robin, menor
carga) que ignorasse essas restricoes enviaria tarefas para workers
incapazes de executa-las. Este roteador resolve isso filtrando primeiro
pela capacidade (as tags do worker precisam cobrir todas as exigidas
pela tarefa) e so entao aplicando o balanceamento de carga entre os
workers que sobraram elegíveis.

## Arquitetura

- `src/affinity_router/router.py` — `AffinityTaskRouter`: mantem as
  tags e a carga atual de cada worker; `route_task` filtra por
  `required_tags.issubset(worker_tags)` e usa `min()` com a carga como
  chave para escolher entre os elegiveis.

## Instalacao

```powershell
pip install -r requirements.txt
```

## Uso

```python
from affinity_router.router import AffinityTaskRouter, NoEligibleWorkerError

router = AffinityTaskRouter()
router.register_worker("worker-gpu-1", tags={"gpu", "regiao-us"})
router.register_worker("worker-cpu-1", tags={"regiao-us"})

try:
    worker_escolhido = router.route_task(required_tags={"gpu"})
    executar_tarefa(worker_escolhido)
    router.complete_task(worker_escolhido)
except NoEligibleWorkerError:
    enfileirar_tarefa_para_quando_houver_capacidade()
```

## Testes

```powershell
pytest -v
```

12 testes cobrindo roteamento por tag correspondente, workers com tags
extras ainda elegiveis, ausencia de worker elegivel, tarefas sem
exigencias, escolha do menos carregado entre elegiveis, reducao de
carga ao concluir, cluster vazio, remocao de worker e contagem de
workers elegiveis.

## Limitacoes conhecidas

- Exige correspondencia exata de tags (superconjunto simples); nao
  suporta exigencias mais ricas como "qualquer uma destas duas tags" ou
  pesos de preferencia entre tags.
- Estado mantido em memoria de processo unico; um roteador real
  distribuido precisaria compartilhar o estado de carga entre instancias
  do proprio roteador.

## Licenca

MIT
