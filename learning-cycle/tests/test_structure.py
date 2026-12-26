from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


class StructureTests(unittest.TestCase):
    def test_core_modules_import_without_legacy_controller(self) -> None:
        import zeus.domain
        import zeus.application
        import zeus.infrastructure
        import zeus.knowledge
        import zeus.learning
        import zeus.generation
        import zeus.observation

        self.assertTrue(hasattr(zeus.domain, "LearnerProfile"))
        self.assertTrue(hasattr(zeus.application, "LearningCycle"))


if __name__ == "__main__":
    unittest.main()
