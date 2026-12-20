"""Run SpecEcho unit tests where native Flask/PortAudio packages may be absent."""
import importlib.util
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(HERE))

if importlib.util.find_spec("flask") is None:
    from portable_test_support import install_flask_stub
    install_flask_stub()
if importlib.util.find_spec("sounddevice") is None:
    from portable_test_support import install_sounddevice_stub
    install_sounddevice_stub()

suite = unittest.defaultTestLoader.discover(str(HERE), pattern="test_*.py")
result = unittest.TextTestRunner(verbosity=2).run(suite)
sys.exit(0 if result.wasSuccessful() else 1)
