"""Compile the current PathLens detector using the selected Python environment."""
from pathlib import Path
import subprocess
import sys
import sysconfig

root = Path(__file__).resolve().parent
output = root / ('pathtree_engine' + sysconfig.get_config_var('EXT_SUFFIX'))
includes = subprocess.check_output(
    [sys.executable, '-m', 'pybind11', '--includes'], text=True
).split()
command = ['g++', '-O3', '-DNDEBUG', '-ffp-contract=off', '-std=c++17',
           '-shared', '-fPIC', *includes, str(root / 'engine.cpp'), '-o', str(output)]
subprocess.run(command, check=True)
print(output)
