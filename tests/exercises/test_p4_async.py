import asyncio
import time

from helpers import key_of, load

m = load(key_of(__file__))


def slow(x):
    time.sleep(0.05)
    return x * 10


def test_threads_overlap_io():
    t0 = time.perf_counter()
    assert m.fetch_all_threads(slow, range(16), workers=16) == [x * 10 for x in range(16)]
    assert time.perf_counter() - t0 < 0.5           # 16 × 50 ms serially would be 0.8 s


def test_gather_limited_respects_limit_and_order():
    state = {"now": 0, "peak": 0}

    def make(i):
        async def job():
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
            await asyncio.sleep(0.02 * (5 - i % 5))
            state["now"] -= 1
            return i * i
        return job

    t0 = time.perf_counter()
    out = asyncio.run(m.gather_limited([make(i) for i in range(12)], limit=3))
    assert out == [i * i for i in range(12)] and state["peak"] == 3
    assert time.perf_counter() - t0 < 1.0


def test_timeout_and_blocking():
    async def quick():
        return "ok"

    async def stuck():
        await asyncio.sleep(5)
        return "late"

    assert asyncio.run(m.with_timeout(quick, 1.0)) == "ok"
    t0 = time.perf_counter()
    assert asyncio.run(m.with_timeout(stuck, 0.05, default="timeout")) == "timeout"
    assert time.perf_counter() - t0 < 1.0

    async def main():
        ticks = 0

        async def ticker():
            nonlocal ticks
            for _ in range(5):
                await asyncio.sleep(0.01)
                ticks += 1

        res, _ = await asyncio.gather(m.run_blocking(slow, 2), ticker())
        return res, ticks

    res, ticks = asyncio.run(main())
    assert res == 20 and ticks == 5                 # the loop kept running while slow() blocked a thread
