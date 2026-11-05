from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def pytest_addoption(parser):
    parser.addoption("--run-genesis", action="store_true", help="Run physical CUDA tests")
    parser.addoption("--run-gs", action="store_true", help="Also run the external GS renderer")
