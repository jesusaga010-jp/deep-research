from frugal_dr.ratelimit import CircuitBreaker, RateLimiter


class FakeTime:
    def __init__(self, t=1000.0):
        self.t = t
        self.sleeps = []

    def clock(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def make(ft, tmp_path, name="api", interval=2.0):
    return RateLimiter(name, interval, tmp_path, clock=ft.clock, sleep=ft.sleep)


def test_first_acquire_does_not_wait(tmp_path):
    ft = FakeTime()
    assert make(ft, tmp_path).acquire() == 0.0
    assert ft.sleeps == []


def test_second_acquire_waits_min_interval(tmp_path):
    ft = FakeTime()
    rl = make(ft, tmp_path)
    rl.acquire()
    waited = rl.acquire()
    assert waited == 2.0
    assert ft.sleeps == [2.0]


def test_partial_elapsed_time_reduces_wait(tmp_path):
    ft = FakeTime()
    rl = make(ft, tmp_path)
    rl.acquire()
    ft.t += 0.5
    assert rl.acquire() == 1.5


def test_no_wait_after_interval_elapsed(tmp_path):
    ft = FakeTime()
    rl = make(ft, tmp_path)
    rl.acquire()
    ft.t += 10
    assert rl.acquire() == 0.0


def test_interval_shared_between_instances(tmp_path):
    ft = FakeTime()
    a = make(ft, tmp_path)
    b = make(ft, tmp_path)
    a.acquire()
    assert b.acquire() == 2.0


def test_different_names_independent(tmp_path):
    ft = FakeTime()
    make(ft, tmp_path, name="x").acquire()
    assert make(ft, tmp_path, name="y").acquire() == 0.0


def test_zero_interval_never_waits(tmp_path):
    ft = FakeTime()
    rl = make(ft, tmp_path, interval=0)
    for _ in range(5):
        assert rl.acquire() == 0.0
    assert ft.sleeps == []


def test_circuit_breaker_opens_and_resets():
    cb = CircuitBreaker(threshold=3)
    assert not cb.open
    cb.record(False)
    cb.record(False)
    assert not cb.open
    cb.record(False)
    assert cb.open
    cb.record(True)
    assert not cb.open
    assert cb.failures == 0


def test_circuit_breaker_success_resets_streak():
    cb = CircuitBreaker(threshold=2)
    cb.record(False)
    cb.record(True)
    cb.record(False)
    assert not cb.open
