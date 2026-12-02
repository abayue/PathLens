"""Compile a separate experiment module from the frozen feature engine."""
from pathlib import Path
import subprocess
import sys
import sysconfig

import pybind11

HERE = Path(__file__).resolve().parent
from pathlens_inputs import FROZEN_SRC
FROZEN = FROZEN_SRC / 'pathlens-release-20261030/engine.cpp'


def main():
    frozen = FROZEN.read_text()
    core, marker, _ = frozen.partition('PYBIND11_MODULE(pathtree_engine,m)')
    assert marker
    changes = {
        'if(table[i].key==k)return &table[i];':
            'if(table[i].key==k)return table[i].down < 0.0 ? nullptr : &table[i];',
        'double early_anchor=0)const{':
            'double early_anchor=0,int shifted_index=-1,double delta=0.0)const{',
        'double local=d+prev-d*prev;if(local<q)':
            'double local=d+prev-d*prev; if(delta!=0.0 && int(i)==shifted_index) '
            'local=std::clamp(local+delta,0.,1.); if(local<q)',
        'double a=d+adjprev-d*adjprev;adj=std::min(adj,a);':
            'double a=d+adjprev-d*adjprev; if(delta!=0.0 && int(i)==shifted_index) '
            'a=std::clamp(a+delta,0.,1.); adj=std::min(adj,a);',
    }
    for old, new in changes.items():
        assert core.count(old) == 1, old
        core = core.replace(old, new)
    (HERE / 'experiment_engine.hpp').write_text(core)
    output = HERE / ('_pathlens_robustness' + sysconfig.get_config_var('EXT_SUFFIX'))
    subprocess.run(['c++', '-O3', '-std=c++17', '-shared', '-fPIC',
                    '-I'+pybind11.get_include(), '-I'+sysconfig.get_paths()['include'],
                    str(HERE / 'native.cpp'), '-o', str(output)], check=True)
    print(output, flush=True)


if __name__ == '__main__':
    main()
