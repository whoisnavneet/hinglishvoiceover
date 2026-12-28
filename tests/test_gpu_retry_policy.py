import unittest
from editor.gpu_retry_policy import GpuPolicy

class GpuRetryPolicyTests(unittest.TestCase):
    def test_scheduled_limit_and_no_counter_reset(self):
        s = {"repairs": {"2": 2}, "initial_attempts": 0}
        p = GpuPolicy("schedule", "", "11")
        self.assertIsNone(p.reserve(s, "repair", [2]))
        self.assertEqual(s["repairs"]["2"], 3)
        self.assertIsNotNone(p.reserve(s, "repair", [2]))
        self.assertEqual(s["repairs"]["2"], 3)

    def test_manual_one_batch_per_run_after_automatic_limit(self):
        s = {"repairs": {"2": 3, "4": 1}}
        first = GpuPolicy("workflow_dispatch", "", "12")
        self.assertIsNone(first.reserve(s, "repair", [2,4]))
        self.assertIsNotNone(first.reserve(s, "repair", [2]))
        self.assertEqual(s["repairs"], {"2": 3, "4": 1})
        self.assertEqual(s["manual_gpu_runs"]["12:1"]["segments"], [2,4])
        self.assertIsNone(GpuPolicy("workflow_dispatch", "", "13").reserve(s, "repair", [2]))
        self.assertIsNotNone(GpuPolicy("push", "", "14").reserve(s, "repair", [2]))

    def test_manual_initial_generation_after_limit(self):
        s = {"initial_attempts": 4}
        p = GpuPolicy("workflow_dispatch", "", "15")
        self.assertIsNone(p.reserve(s, "initial"))
        self.assertIsNotNone(p.reserve(s, "repair", [2]))
        self.assertEqual(s["initial_attempts"], 4)
        self.assertIsNotNone(GpuPolicy("schedule", "", "16").reserve(s, "initial"))

    def test_approval_cannot_start_gpu(self):
        s = {}
        for decision in ("APPROVED", "REJECTED"):
            self.assertIsNotNone(GpuPolicy("workflow_dispatch", decision, "17").reserve(s, "repair", [2]))
        self.assertEqual(s, {})

    def test_manual_rerun_attempt_is_new_reservation(self):
        s = {"repairs": {"2": 3}}
        self.assertIsNone(GpuPolicy("workflow_dispatch", "", "18", "1").reserve(s, "repair", [2]))
        self.assertIsNone(GpuPolicy("workflow_dispatch", "", "18", "2").reserve(s, "repair", [2]))

    def test_automatic_initial_limit(self):
        s = {}
        p = GpuPolicy("push", "", "19")
        for _ in range(4):
            self.assertIsNone(p.reserve(s, "initial"))
        self.assertIsNotNone(p.reserve(s, "initial"))
        self.assertEqual(s["initial_attempts"], 4)

if __name__ == "__main__":
    unittest.main()
