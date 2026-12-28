"""Durable GPU reservation policy for the unified production controller."""
from dataclasses import dataclass

AUTO_REPAIR_LIMIT = 3
AUTO_INITIAL_LIMIT = 1 + AUTO_REPAIR_LIMIT

@dataclass(frozen=True)
class GpuPolicy:
    event: str
    decision: str
    run_id: str
    run_attempt: str = "1"

    @property
    def manual(self):
        # Telegram APPROVED/REJECTED dispatches never authorize GPU work.
        return self.event == "workflow_dispatch" and not self.decision

    @property
    def key(self):
        if not self.run_id.isdigit() or not self.run_attempt.isdigit():
            raise ValueError("Manual GPU retry requires a valid GitHub run identity")
        return f"{self.run_id}:{self.run_attempt}"

    def reserve(self, state, kind, indices=()):
        """Mutate counters only when allowed. Caller MUST checkpoint before GPU."""
        if kind not in ("initial", "repair"):
            raise ValueError("Unknown GPU operation")
        indices = sorted(set(indices))
        if kind == "repair" and (not indices or any(type(i) is not int or not 0 <= i < 7 for i in indices)):
            raise ValueError("Invalid repair indices")
        if self.decision:
            return "Telegram publication decisions do not authorize GPU generation."
        if self.manual:
            key = self.key
            ledger = state.setdefault("manual_gpu_runs", {})
            if key in ledger:
                return "This manual run has used its GPU attempt. Start a new manual workflow run for another attempt."
            ledger[key] = {"operation": kind, "segments": indices if kind == "repair" else list(range(7))}
            # Manual invocations never reset or consume the automatic budget.
            return None
        if kind == "initial":
            n = state.get("initial_attempts", 0)
            if n >= AUTO_INITIAL_LIMIT:
                return "Automatic initial narration limit reached (one generation plus three retries). Start a manual workflow run for another attempt."
            state["initial_attempts"] = n + 1
            return None
        repairs = state.setdefault("repairs", {})
        exhausted = [i for i in indices if repairs.get(str(i), 0) >= AUTO_REPAIR_LIMIT]
        if exhausted:
            return f"Automatic audio retry limit reached for segments {exhausted}. Start a manual workflow run for one additional selective GPU attempt."
        for i in indices:
            repairs[str(i)] = repairs.get(str(i), 0) + 1
        return None
