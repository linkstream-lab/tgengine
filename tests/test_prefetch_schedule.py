from tgengine.engine.prefetch_schedule import PrefetchSchedule
from tgengine.engine.feature_placement import HostCacheTrial


def test_host_cache_trial_releases_unprofitable_cache_and_rechecks_new_region():
    class Graph:
        host_feature_cache_bytes = 0

        def configure_host_feature_cache(self, budget, *, training_reserve_bytes=0):
            self.host_feature_cache_bytes = budget

    graph = Graph()
    policy = HostCacheTrial(8 * 2**20, 0)
    for region, cached_rate, selected in [(0, 1.01, False), (1, 0.8, True)]:
        while (schedule := policy.begin(graph, region)) is not None:
            assert graph._host_cache_enabled == schedule.candidate
            _run_window(schedule, cached_rate if schedule.candidate else 1)
            if schedule.decision_count:
                policy.finish(graph)
        assert graph._host_cache_enabled is selected
        assert graph.host_feature_cache_bytes == (policy.budget if selected else 0)
    assert [entry["cache_mib"] for entry in policy.decisions] == [0, 8]


def _run_window(schedule, seconds_per_batch):
    batches = schedule.remaining
    elapsed = batches * seconds_per_batch if schedule.measuring else None
    schedule.observe(elapsed, batches)


def _run_initial_probe(schedule, sync_rate, prefetch_rate):
    assert not schedule.prefetch
    _run_window(schedule, 0)
    assert schedule.prefetch
    _run_window(schedule, 0)
    for prefetch in (False, True, True, False):
        assert schedule.prefetch == prefetch
        _run_window(schedule, prefetch_rate if prefetch else sync_rate)


def test_prefetch_probe_uses_balanced_full_windows_across_epochs():
    schedule = PrefetchSchedule()
    _run_window(schedule, 0)
    _run_window(schedule, 0)
    for prefetch, rate in ((False, 3), (True, 2), (True, 2), (False, 3)):
        assert schedule.prefetch == prefetch
        for _ in range(7):
            schedule.observe(rate, 1)
            assert schedule.prefetch == prefetch
            assert schedule.decision_count == 0
        schedule.observe(rate, 1)
    assert schedule.summary() == {
        "selected_prefetch": True,
        "decision_count": 1,
        "switch_count": 1,
        "sampled_batches": 32,
        "sync_seconds_per_batch": 3,
        "prefetch_seconds_per_batch": 2,
    }


def test_prefetch_probe_resists_noise_and_backs_off():
    schedule = PrefetchSchedule()
    _run_initial_probe(schedule, 1.0, 0.98)
    assert not schedule.selected

    for _ in range(8):
        assert schedule.remaining == 32
        _run_window(schedule, 1)
    for rate in (1, 1.1, 0.7, 1):
        assert schedule.remaining == 8
        _run_window(schedule, rate)
    assert not schedule.selected
    assert schedule.decision_count == 2

    for _ in range(16):
        assert schedule.remaining == 32
        _run_window(schedule, 1)
    assert schedule.remaining == 8


def test_prefetch_reprobes_on_sustained_drift_and_can_switch_back():
    schedule = PrefetchSchedule()
    _run_initial_probe(schedule, 2, 1)
    assert schedule.selected
    for rate in (1, 1.5, 1, 1.5, 1.5):
        assert schedule.prefetch
        assert schedule.remaining == 32
        _run_window(schedule, rate)
    for prefetch in (True, False, False, True):
        assert schedule.prefetch == prefetch
        assert schedule.remaining == 8
        _run_window(schedule, 1.5 if prefetch else 1)
    assert not schedule.selected
    assert schedule.summary()["switch_count"] == 2
