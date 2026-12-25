from typing import Dict, FrozenSet, Set


class NoEligibleWorkerError(Exception):
    pass


class UnknownWorkerError(Exception):
    pass


class AffinityTaskRouter:
    """Roteia tarefas para workers com base em afinidade de
    capacidades (tags): cada worker anuncia o conjunto de tags que
    possui (ex: {'gpu', 'regiao-us-east'}), e cada tarefa exige um
    subconjunto de tags para poder rodar -- o roteador so considera
    elegivel um worker cujas tags sejam um SUPERCONJUNTO das exigidas
    pela tarefa, e entre os elegiveis escolhe o menos carregado.

    Isso resolve o problema de escalonamento heterogeneo: nem todo
    worker de um cluster consegue executar qualquer tarefa (ex: uma
    tarefa de inferencia de ML exige um worker com GPU; uma tarefa que
    processa dados de clientes europeus pode exigir, por conformidade,
    rodar em um worker na regiao certa). Rotear ignorando essas
    restricoes enviaria tarefas para workers incapazes de executa-las;
    este roteador filtra por capacidade primeiro, e so entao balanceia
    carga entre os workers capazes.
    """

    def __init__(self):
        self._worker_tags: Dict[str, FrozenSet[str]] = {}
        self._worker_load: Dict[str, int] = {}

    def register_worker(self, worker_id: str, tags: Set[str]) -> None:
        self._worker_tags[worker_id] = frozenset(tags)
        self._worker_load[worker_id] = 0

    def unregister_worker(self, worker_id: str) -> None:
        self._worker_tags.pop(worker_id, None)
        self._worker_load.pop(worker_id, None)

    def _eligible_workers(self, required_tags: Set[str]):
        required = frozenset(required_tags)
        return [
            worker_id
            for worker_id, tags in self._worker_tags.items()
            if required.issubset(tags)
        ]

    def route_task(self, required_tags: Set[str]) -> str:
        eligible = self._eligible_workers(required_tags)
        if not eligible:
            raise NoEligibleWorkerError(
                f"nenhum worker registrado possui todas as tags exigidas: {sorted(required_tags)}"
            )

        chosen_worker = min(eligible, key=lambda worker_id: self._worker_load[worker_id])
        self._worker_load[chosen_worker] += 1
        return chosen_worker

    def complete_task(self, worker_id: str) -> None:
        if worker_id not in self._worker_load:
            raise UnknownWorkerError(f"worker desconhecido: '{worker_id}'")
        self._worker_load[worker_id] = max(0, self._worker_load[worker_id] - 1)

    def load(self, worker_id: str) -> int:
        if worker_id not in self._worker_load:
            raise UnknownWorkerError(f"worker desconhecido: '{worker_id}'")
        return self._worker_load[worker_id]

    def eligible_worker_count(self, required_tags: Set[str]) -> int:
        return len(self._eligible_workers(required_tags))
