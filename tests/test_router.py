import pytest

from affinity_router.router import AffinityTaskRouter, NoEligibleWorkerError, UnknownWorkerError


def test_routes_to_worker_with_matching_tags():
    router = AffinityTaskRouter()
    router.register_worker("worker-gpu-1", tags={"gpu", "regiao-us"})
    router.register_worker("worker-cpu-1", tags={"regiao-us"})

    chosen = router.route_task(required_tags={"gpu"})
    assert chosen == "worker-gpu-1"


def test_worker_with_extra_tags_still_eligible():
    router = AffinityTaskRouter()
    router.register_worker("worker-1", tags={"gpu", "regiao-us", "ssd"})
    chosen = router.route_task(required_tags={"gpu"})
    assert chosen == "worker-1"


def test_worker_missing_required_tag_is_not_eligible():
    router = AffinityTaskRouter()
    router.register_worker("worker-sem-gpu", tags={"regiao-us"})
    with pytest.raises(NoEligibleWorkerError):
        router.route_task(required_tags={"gpu"})


def test_task_with_no_required_tags_can_go_to_any_worker():
    router = AffinityTaskRouter()
    router.register_worker("worker-1", tags={"gpu"})
    chosen = router.route_task(required_tags=set())
    assert chosen == "worker-1"


def test_routes_to_least_loaded_eligible_worker():
    router = AffinityTaskRouter()
    router.register_worker("worker-a", tags={"gpu"})
    router.register_worker("worker-b", tags={"gpu"})

    router.route_task(required_tags={"gpu"})  # vai para worker-a (primeiro, empatado)
    chosen = router.route_task(required_tags={"gpu"})  # deve ir para worker-b, menos carregado
    assert chosen == "worker-b"


def test_complete_task_reduces_worker_load():
    router = AffinityTaskRouter()
    router.register_worker("worker-a", tags={"gpu"})
    router.route_task(required_tags={"gpu"})
    assert router.load("worker-a") == 1

    router.complete_task("worker-a")
    assert router.load("worker-a") == 0


def test_no_eligible_worker_when_cluster_is_empty():
    router = AffinityTaskRouter()
    with pytest.raises(NoEligibleWorkerError):
        router.route_task(required_tags={"gpu"})


def test_unregistering_worker_removes_it_from_routing():
    router = AffinityTaskRouter()
    router.register_worker("worker-a", tags={"gpu"})
    router.unregister_worker("worker-a")
    with pytest.raises(NoEligibleWorkerError):
        router.route_task(required_tags={"gpu"})


def test_load_for_unknown_worker_raises():
    router = AffinityTaskRouter()
    with pytest.raises(UnknownWorkerError):
        router.load("worker-fantasma")


def test_complete_task_for_unknown_worker_raises():
    router = AffinityTaskRouter()
    with pytest.raises(UnknownWorkerError):
        router.complete_task("worker-fantasma")


def test_load_never_goes_negative():
    router = AffinityTaskRouter()
    router.register_worker("worker-a", tags=set())
    router.complete_task("worker-a")  # completar sem ter rotacionado nada
    assert router.load("worker-a") == 0


def test_eligible_worker_count_reflects_matching_workers():
    router = AffinityTaskRouter()
    router.register_worker("worker-gpu-1", tags={"gpu"})
    router.register_worker("worker-gpu-2", tags={"gpu"})
    router.register_worker("worker-cpu-1", tags={"cpu"})

    assert router.eligible_worker_count(required_tags={"gpu"}) == 2
