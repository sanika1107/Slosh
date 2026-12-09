"""Routing policies: SLOSH and the baselines B1-B6 (proposal Section 8.7).

A policy decides, for every item, which tiers it visits. It never sees ground truth.
Job kinds:  'escalate' (tier 2), 'defer' (tier 3 after tier 2), 'audit' (tier 3 sample),
'ref' (tier 3 directly, baselines).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from .engine import Engine, ItemState, Job
    from .llm import LLMResult


class Policy:
    name = "base"
    tiers: tuple[int, ...] = (2, 3)
    uses_guard = False
    reported = "naive"
    online_proxy = False

    def __init__(self, engine: "Engine"):
        self.e = engine
        self.p = engine.cfg["policy"]
        self.rng = engine.rng

    def route(self, it: "ItemState") -> None:
        raise NotImplementedError

    def on_result(self, job: "Job", res: "LLMResult") -> None:
        raise NotImplementedError

    def control_step(self) -> None:
        pass

    def telemetry(self) -> dict:
        return {}

    # helpers shared by the cascade-style baselines
    def _escalate(self, it: "ItemState") -> None:
        it.R, it.K_sel, it.pi = True, True, 1.0
        self.e.enqueue(it, 2, "escalate")

    def _cascade_result(self, job: "Job", res: "LLMResult", allow_defer: bool = True) -> None:
        it = job.item
        if job.kind == "escalate":
            it.h2, it.g2 = (res.label, res.conf) if res.ok else (None, 0.0)
            if allow_defer and (not res.ok or res.conf < float(self.p["tau2"])):
                it.deferred = True
                self.e.enqueue(it, 3, "defer")
            elif res.ok:
                it.hhat, it.K_done = res.label, True
        elif job.kind in ("defer", "ref") and res.ok:
            it.y = it.hhat = res.label
            it.K_done = True
            if self.online_proxy:
                self.e.feedback(it, res.label)


class ProxyOnly(Policy):
    """B6: every item keeps its proxy label."""

    name, tiers = "proxy_only", ()

    def route(self, it):
        it.route = "proxy"


class ReferenceOnly(Policy):
    """B1: every item is labelled by the reference model, in arrival order; results wait for all of them."""

    name, tiers = "reference_only", (3,)

    def route(self, it):
        it.route = "ref"
        it.R, it.K_sel, it.pi = True, True, 1.0
        self.e.enqueue(it, 3, "ref")

    def on_result(self, job, res):
        self._cascade_result(job, res)


class StaticCascade(Policy):
    """B2: proxy -> small LLM if g1 < tau1 -> reference if g2 < tau2, with fixed thresholds."""

    name = "static_cascade"

    def route(self, it):
        if it.g1 < float(self.p["tau1"]):
            it.route = "cascade"
            self._escalate(it)
        else:
            it.route = "proxy"

    def on_result(self, job, res):
        self._cascade_result(job, res)


class OCLStyle(StaticCascade):
    """B3 (simplified Online Cascade Learning): the static cascade whose proxy keeps learning
    from reference labels; deferral adapts to cost through the improving proxy, not to load."""

    name, online_proxy = "ocl_style", True


class LoadAdaptive(Policy):
    """B4: load-adaptive model selection. The reference model while its backlog is small,
    the small LLM while its backlog is small, otherwise the proxy. Results are counted naively."""

    name = "load_adaptive"

    def route(self, it):
        la = self.p["load_adaptive"]
        if self.e.backlog(3) < float(la["tier3_max_backlog_s"]):
            it.route = "ref"
            it.R, it.K_sel, it.pi = True, True, 1.0
            self.e.enqueue(it, 3, "ref")
        elif self.e.backlog(2) < float(la["tier2_max_backlog_s"]):
            it.route = "small"
            self._escalate(it)
        else:
            it.route = "proxy"

    def on_result(self, job, res):
        self._cascade_result(job, res, allow_defer=False)


class RandomShed(Policy):
    """B5: Aurora-style random load shedding with proxy fallback. A feedback controller sets the
    shedding probability so that the reference backlog stays near a target."""

    name, tiers = "random_shed", (3,)

    def __init__(self, engine):
        super().__init__(engine)
        self.drop = 0.0

    def route(self, it):
        if self.rng.random() < self.drop:
            it.route = "proxy"
            return
        it.route = "ref"
        it.R, it.K_sel, it.pi = True, True, 1.0
        self.e.enqueue(it, 3, "ref")

    def on_result(self, job, res):
        self._cascade_result(job, res)

    def control_step(self):
        rs = self.p["random_shed"]
        target = float(rs["target_backlog_s"])
        err = (self.e.backlog(3) - target) / target
        self.drop = min(max(self.drop + float(rs["gain"]) * err, 0.0), 0.99)

    def telemetry(self):
        return {"drop_prob": round(self.drop, 4)}


class SLOSH(Policy):
    """The proposed policy: stratified probabilistic escalation, audits, the unbiased
    estimator, the drift-plus-penalty controller and the deadline guard."""

    name = "slosh"

    def __init__(self, engine):
        super().__init__(engine)
        self.uses_guard = bool(self.p["deadline_guard"])
        self.reported = self.p["estimator"]
        self.online_proxy = bool(self.p["proxy_online_update"])
        self.ctrl = engine.controller

    def route(self, it):
        z = it.z
        self.ctrl.observe_arrival(z)
        d = self.ctrl.decisions[z]
        it.alpha = d.alpha
        if d.eligible:
            it.R, it.pi = True, d.pi
            if self.rng.random() < d.pi:
                it.K_sel = True
                it.route = "escalate"
                self.e.enqueue(it, 2, "escalate")
            else:
                it.route = "shed"
        else:
            it.route = "proxy"
            if self.rng.random() < d.alpha:
                it.A_sel = True
                self.e.enqueue(it, 3, "audit")

    def on_result(self, job, res):
        it, c = job.item, self.ctrl
        if job.kind == "escalate":
            it.h2, it.g2 = (res.label, res.conf) if res.ok else (None, 0.0)
            deferred = (not res.ok) or res.conf < float(self.p["tau2"])
            c.observe_tier2(it.z, deferred)
            if deferred:
                it.deferred = True
                self.e.enqueue(it, 3, "defer")
            else:
                it.hhat, it.K_done = res.label, True
                c.observe_path_done(it.z, it.h1, res.label)
                if self.rng.random() < it.alpha:
                    it.A_sel = True
                    self.e.enqueue(it, 3, "audit")
        elif job.kind == "defer":
            if res.ok:
                it.y = it.hhat = res.label
                it.K_done = True
                c.observe_path_done(it.z, it.h1, res.label)
                c.observe_reference(it.z, it.h1, res.label, 1.0 / max(it.pi, 1e-9))
                self._learn(it, res.label)
        elif job.kind == "audit":
            if res.ok:
                it.y = res.label
                it.A_done = True
                if it.R:
                    c.observe_final_audit(it.z, it.h1, it.hhat, res.label)
                    c.observe_reference(it.z, it.h1, res.label, 1.0 / max(it.pi * it.alpha, 1e-9))
                else:
                    c.observe_reference(it.z, it.h1, res.label, 1.0 / max(it.alpha, 1e-9))
                self._learn(it, res.label)

    def _learn(self, it, y):
        if self.online_proxy:
            self.e.feedback(it, y)

    def control_step(self):
        self.ctrl.step(self.e.backlog_total())

    def telemetry(self):
        return self.ctrl.summary()


POLICY_CLASSES = {
    cls.name: cls for cls in (SLOSH, ReferenceOnly, StaticCascade, OCLStyle, LoadAdaptive, RandomShed, ProxyOnly)
}


def make_policy(engine: "Engine") -> Policy:
    return POLICY_CLASSES[engine.cfg["policy"]["name"]](engine)
