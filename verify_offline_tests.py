"""Run file-only regression tests. Do not start even a loopback Web server."""
import sys
import unittest


def flatten(suite):
    for case in suite:
        if isinstance(case, unittest.TestSuite):
            yield from flatten(case)
        else:
            yield case


if __name__ == "__main__":
    tests = list(flatten(unittest.defaultTestLoader.discover(".")))
    offline = [t for t in tests if not t.id().startswith("tests.test_field_web.WebTest.")]
    print("Discovered:",len(tests),"Offline:",len(offline),"Web tests excluded:",len(tests)-len(offline))
    result = unittest.TextTestRunner(verbosity=0).run(unittest.TestSuite(offline))
    print("Passed:",result.testsRun-len(result.failures)-len(result.errors)-len(result.skipped),
          "Skipped:",len(result.skipped))
    sys.exit(0 if result.wasSuccessful() else 1)
