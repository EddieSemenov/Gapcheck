"""The interface every policy sits behind, scripted or learned."""

from __future__ import annotations

from parol6_manipulation.sim.env import Action, Observation


class Policy:
    """Lifecycle: load() once, then per episode reset() followed by act() whenever the last chunk has run out.

    act() returns 1 to MAX_CHUNK actions; they are executed in order before act() is called again with a fresh
    observation. Set `privileged = True` only for policies that are allowed to read ground truth
    (Observation.truth); everything else gets None there.
    """

    name = "policy"
    privileged = False

    def load(self) -> None:
        """Load weights, build models, warm up."""

    def reset(self) -> None:
        """Called before the first act() of every episode."""

    def act(self, obs: Observation) -> list[Action]:
        raise NotImplementedError

    def report(self) -> dict:
        """Optional per-episode diagnostics (for failure labels), read after the episode ends."""
        return {}
