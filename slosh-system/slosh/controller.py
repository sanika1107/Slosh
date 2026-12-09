"""The overload controller: Lyapunov drift-plus-penalty (proposal Section 8.3).

Every control interval the controller prices inference work at

    P(t) = max(B(t) - B_free, 0) + beta * Z(t) + gamma,

where B(t) is the backlog of LLM work in seconds, B_free is the backlog that windows can absorb
and still meet the deadline (a fraction of the deadline slack), and Z(t) is a virtual queue that grows
whenever a window needs the deadline guard more often than the target rate epsilon. For
every stratum it then minimizes  V * (expected squared error) + P(t) * (work admitted),
which is separable across strata and items, so the forecast arrival counts cancel.

For an eligible stratum (escalation path) the per-item objective is
    V * (psi(alpha) / pi - rho1) + P * pi * sbar(alpha),
    psi(alpha) = sigma2 + 2*kappa + rho/alpha,   sbar(alpha) = s2 + q*s3 + alpha*(1-q)*s3,
with closed-form coordinates
    pi*    = clip( sqrt(V * psi / (P * sbar)),               pi_min, 1 )
    alpha* = clip( sqrt(V * rho / (P * (1-q) * s3)) / pi,    alpha_min, 1 ).
For a stratum handled by the proxy with audits only,
    V * (rho1/alpha - rho1) + P * alpha * s3,   alpha* = clip( sqrt(V * rho1 / (P * s3)), alpha_min, 1 ).
The stratum is made eligible when the escalation path has the lower cost. When the system
is idle P is tiny, alpha* -> 1 and every item is sent straight to the reference model;
as the backlog grows the controller moves work to the cheaper tiers and to sampling.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


class Ratio:
    """A running weighted mean with a prior and exponential forgetting."""

    __slots__ = ("num", "den", "num0", "den0")

    def __init__(self, prior: float, weight: float = 4.0):
        self.num = 0.0
        self.den = 0.0
        self.num0 = prior * weight
        self.den0 = weight

    def add(self, x: float, w: float = 1.0) -> None:
        self.num += w * x
        self.den += w

    def decay(self, factor: float) -> None:
        self.num *= factor
        self.den *= factor

    @property
    def value(self) -> float:
        return (self.num + self.num0) / (self.den + self.den0)


class StratumStats:
    def __init__(self, prior_proxy_error: float):
        self.e1 = Ratio(prior_proxy_error)      # P(y != h1)
        self.diff = Ratio(prior_proxy_error)    # P(hhat != h1) among kept items whose LLM path finished
        self.q = Ratio(0.3)                     # P(deferred to the reference | kept)
        self.e2 = Ratio(0.15)                   # P(y != h2 | finalized by the small LLM)
        self.kappa = Ratio(0.0)                 # E[<e_h2 - e_h1, e_y - e_h2> | finalized by the small LLM]
        self.arrivals = Ratio(0.0, 1e-9)        # forgetting count of arrivals (telemetry weights)

    def decay(self, f: float) -> None:
        for r in (self.e1, self.diff, self.q, self.e2, self.kappa):
            r.decay(f)
        self.arrivals.decay(f)

    def rho1(self) -> float:
        return 2.0 * self.e1.value

    def terms(self, alpha: float) -> tuple[float, float, float]:
        q = self.q.value
        sigma2 = 2.0 * self.diff.value
        rho = 2.0 * (1.0 - q) * self.e2.value
        kappa = (1.0 - q) * self.kappa.value
        psi = max(sigma2 + 2.0 * kappa + rho / alpha, 1e-4)
        return psi, rho, q


@dataclass
class Decision:
    eligible: bool
    pi: float
    alpha: float


def _clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


class Controller:
    def __init__(self, pcfg: dict, n_classes: int, s2: float, s3: float, V: float,
                 free_backlog_s: float = 0.0):
        self.p = pcfg
        self.n_classes = n_classes
        self.free_backlog = float(free_backlog_s)
        self.bins = [0.0] + list(pcfg["conf_bins"])
        self.n_bins = len(self.bins)
        self.n_strata = n_classes * self.n_bins
        mids = [(lo + hi) / 2 for lo, hi in zip(self.bins, self.bins[1:] + [1.0])]
        if pcfg["stratify"]:
            self.stats = [StratumStats(1.0 - mids[z % self.n_bins]) for z in range(self.n_strata)]
        else:
            self.stats = [StratumStats(1.0 - sum(mids) / len(mids))]
        self.s = {2: s2, 3: s3}   # capacity-seconds of work per call, per tier
        self.V = V
        self.Z = 0.0
        self.price = 0.0
        self.backlog = 0.0
        self.decisions = [Decision(False, 1.0, 1.0) for _ in range(self.n_strata)]
        self.guard_events = 0
        self.windows_seen = 0
        self._decay = 0.5 ** (pcfg["control_interval_s"] / pcfg["stats_half_life_s"])

    # ---------------------------------------------------------------- strata
    def stratum(self, label: int, conf: float) -> int:
        b = 0
        for i, edge in enumerate(self.bins[1:], start=1):
            if conf >= edge:
                b = i
        return label * self.n_bins + b

    def bin_low(self, z: int) -> float:
        return self.bins[z % self.n_bins]

    def _st(self, z: int) -> StratumStats:
        return self.stats[z] if self.p["stratify"] else self.stats[0]

    # ----------------------------------------------------------- observations
    def observe_arrival(self, z: int) -> None:
        self._st(z).arrivals.add(1.0)

    def observe_service(self, tier: int, latency: float, concurrency: int) -> None:
        work = latency / max(concurrency, 1)
        self.s[tier] = 0.9 * self.s[tier] + 0.1 * work

    def observe_tier2(self, z: int, deferred: bool) -> None:
        self._st(z).q.add(1.0 if deferred else 0.0)

    def observe_path_done(self, z: int, h1: int, hhat: int) -> None:
        self._st(z).diff.add(1.0 if hhat != h1 else 0.0)

    def observe_final_audit(self, z: int, h1: int, h2: int, y: int) -> None:
        st = self._st(z)
        st.e2.add(1.0 if y != h2 else 0.0)
        # <e_h2 - e_h1, e_y - e_h2> for one-hot vectors
        st.kappa.add(float(h2 == y) - 1.0 - float(h1 == y) + float(h1 == h2))

    def observe_reference(self, z: int, h1: int, y: int, weight: float) -> None:
        self._st(z).e1.add(1.0 if y != h1 else 0.0, weight)

    def on_window_emitted(self, guard: bool) -> None:
        self.windows_seen += 1
        self.guard_events += int(guard)
        if self.p["use_virtual_queue"]:
            self.Z = max(self.Z + (1.0 if guard else 0.0) - float(self.p["epsilon"]), 0.0)

    # ----------------------------------------------------------------- control
    def _solve(self, st: StratumStats, P: float) -> tuple[float, Decision, float, Decision]:
        V, s2, s3 = self.V, self.s[2], self.s[3]
        a_min, pi_min = float(self.p["alpha"]), float(self.p["pi_min"])
        adapt_a = self.p["adapt_alpha"]
        rho1 = st.rho1()
        # proxy path with audits
        a_ne = _clip(math.sqrt(V * rho1 / (P * s3)), a_min, 1.0) if adapt_a else a_min
        cost_ne = V * max(rho1 / a_ne - rho1, 0.0) + P * a_ne * s3
        # escalation path: a few rounds of coordinate descent on (pi, alpha)
        a = a_min
        pi = 1.0
        for _ in range(6):
            psi, rho, q = st.terms(a)
            sbar = s2 + q * s3 + a * (1 - q) * s3
            pi = _clip(math.sqrt(V * psi / (P * sbar)), pi_min, 1.0)
            if adapt_a and rho > 0 and q < 1:
                a = _clip(math.sqrt(V * rho / (P * (1 - q) * s3)) / pi, a_min, 1.0)
        psi, rho, q = st.terms(a)
        sbar = s2 + q * s3 + a * (1 - q) * s3
        cost_e = V * max(psi / pi - rho1, 0.0) + P * pi * sbar
        return cost_e, Decision(True, pi, a), cost_ne, Decision(False, 1.0, a_ne)

    def step(self, backlog_s: float) -> list[Decision]:
        for st in self.stats:
            st.decay(self._decay)
        self.backlog = backlog_s
        # Work queued below the safe level costs nothing: windows can absorb that much delay and
        # still meet the deadline. Only the excess is priced, so the spare time budget is used.
        excess = max(backlog_s - self.free_backlog, 0.0)
        self.price = excess + float(self.p["beta"]) * self.Z + float(self.p["gamma"])
        P = max(self.price, 1e-6)
        tau1 = float(self.p["tau1"])
        if self.p["stratify"]:
            for z, st in enumerate(self.stats):
                cost_e, dec_e, cost_ne, dec_ne = self._solve(st, P)
                if self.p["adapt_eligibility"]:
                    self.decisions[z] = dec_e if cost_e < cost_ne else dec_ne
                else:
                    self.decisions[z] = dec_e if self.bin_low(z) < tau1 else dec_ne
        else:
            _, dec_e, _, dec_ne = self._solve(self.stats[0], P)
            for z in range(self.n_strata):
                self.decisions[z] = dec_e if self.bin_low(z) < tau1 else dec_ne
        return self.decisions

    def summary(self) -> dict:
        weights = [self._st(z).arrivals.value for z in range(self.n_strata)]
        total = sum(weights) or 1.0
        elig = sum(w for w, d in zip(weights, self.decisions) if d.eligible) / total
        pis = [(w, d.pi) for w, d in zip(weights, self.decisions) if d.eligible]
        pw = sum(w for w, _ in pis)
        mean_pi = sum(w * p for w, p in pis) / pw if pw > 0 else None
        mean_alpha = sum(w * d.alpha for w, d in zip(weights, self.decisions)) / total
        return {
            "price": round(self.price, 4),
            "Z": round(self.Z, 4),
            "V": self.V,
            "eligible_share": round(elig, 4),
            "mean_pi": None if mean_pi is None else round(mean_pi, 4),
            "mean_alpha": round(mean_alpha, 4),
            "s2": round(self.s[2], 4),
            "s3": round(self.s[3], 4),
            "free_backlog": round(self.free_backlog, 3),
        }

    def moments(self) -> list[dict]:
        """Pooled per-stratum disagreement statistics, used for the model-based variance floor."""
        out = []
        for z in range(self.n_strata):
            st = self._st(z)
            out.append({"e1": st.e1.value, "diff": st.diff.value, "q": st.q.value,
                        "e2": st.e2.value, "kappa": st.kappa.value})
        return out


def auto_V(target_excess_s: float, peak_rate: float, s2: float, s3: float, psi0: float = 2.0) -> float:
    """Pick V so that, at the peak arrival rate, the backlog settles about `target_excess_s`
    above the free level.

    At equilibrium the controller admits work at the service rate (lambda * pi * sbar = 1),
    and the closed-form keep probabilities then give a price P* ~= V * psi * sbar * lambda^2.
    The price is the backlog above the free level, so V = target / (psi * sbar * lambda^2).
    The virtual queue corrects the remaining error online.
    """
    sbar = s2 + 0.5 * s3
    return target_excess_s / max(peak_rate**2 * psi0 * sbar, 1e-9)
