"""Importable callables for the process pool tests (a worker imports them by name)."""
import os
import time


def square(x):
    return x * x


def pid():
    return os.getpid()


def crash():
    os._exit(7)


def sleep_then(x, seconds=0.0):
    time.sleep(seconds)
    return x


def boom():
    raise ValueError("bad input")


def noisy():
    print("hello from worker")
    return 1


def unpicklable_result():
    return lambda: 1


def burn(n=200000):
    t = 0
    for i in range(n):
        t += i
    return t


def main_guard_marker(path):
    return os.path.exists(path)
