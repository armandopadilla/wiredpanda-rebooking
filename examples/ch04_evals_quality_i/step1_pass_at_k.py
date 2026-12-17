"""pass@k vs pass^k, with no model and no API: why one lucky success isn't reliability.

Run: python -m examples.ch04_evals_quality_i.step1_pass_at_k
"""

from math import comb


def pass_at_k(n: int, c: int, k: int) -> float:
    """Chance that at least one of k tries succeeds, from n tries with c successes."""
    return 1.0 if n - c < k else 1 - comb(n - c, k) / comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Chance that all k tries succeed: C(c, k) / C(n, k), the tau-bench estimator."""
    return comb(c, k) / comb(n, k)


if __name__ == "__main__":
    # One case, run 8 times, passed 6 times: a 75% success rate.
    n, c = 8, 6
    for k in (1, 2, 4):
        print(f"k={k}: pass@k {pass_at_k(n, c, k):.2f}   pass^k {pass_hat_k(n, c, k):.2f}")
