"""Compile the detector used with categorical AS relationships."""
from pathlib import Path
import subprocess
import sys
import sysconfig

import pybind11


source, directory = map(Path, sys.argv[1:])
output = directory / ('comparison_vf' + sysconfig.get_config_var('EXT_SUFFIX'))
subprocess.run(['c++', '-O3', '-std=c++17', '-shared', '-fPIC',
                '-I'+pybind11.get_include(), '-I'+sysconfig.get_paths()['include'],
                str(source), '-o', str(output)], check=True)
