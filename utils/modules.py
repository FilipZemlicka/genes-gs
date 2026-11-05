"""Load integrations whose directory names are reserved for external engines."""
import importlib.util
import sys
from utils.config import ROOT


def integration(relative_path):
    path = ROOT / relative_path
    name = "_genes_gs_" + relative_path.replace("/", "_").replace("-", "_").replace(".", "_")
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise
    return sys.modules[name]

