import os, shutil, subprocess, re
from pathlib import Path
from .setup import find_tool

def binaries(root, explicit=None):
    dirs=[Path(explicit)] if explicit else [root/'.runtime/llama.cpp/build/bin',Path('/opt/llama.cpp/build/bin')]
    out={}
    for name in ('llama-bench','llama-server'):
        for d in dirs:
            if (d/name).is_file() and os.access(d/name,os.X_OK): out[name]=str((d/name).resolve()); break
        if name not in out and not explicit and shutil.which(name): out[name]=shutil.which(name)
    return out

def install(root,hw,revision,run,jobs=None):
    if not re.fullmatch(r'[0-9a-fA-F]{7,40}',revision): raise ValueError('Supply pinned llama.cpp commit SHA, not branch')
    for tool in ('git','cmake','ninja'):
        if not shutil.which(tool): raise RuntimeError('Missing prerequisite: '+tool)
    if hw['backend']=='cuda' and not find_tool('nvcc'): raise RuntimeError('CUDA toolkit nvcc unavailable. Install toolkit separately; never install Linux driver in WSL.')
    dest=root/'.runtime/llama.cpp'; dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists(): raise RuntimeError('Runtime directory exists; reuse or choose another workspace; no overwrite')
    run(['git','clone','https://github.com/ggml-org/llama.cpp.git',str(dest)],'clone')
    run(['git','-C',str(dest),'checkout','--detach',revision],'checkout')
    args=['cmake','-S',str(dest),'-B',str(dest/'build'),'-G','Ninja','-DCMAKE_BUILD_TYPE=Release']
    if hw['backend']=='cuda':
        arch=sorted({g['compute_cap'].replace('.','') for g in hw['gpus'] if re.fullmatch(r'\d+\.\d+',g['compute_cap'])})
        args+=['-DGGML_CUDA=ON','-DGGML_CUDA_FA_ALL_QUANTS=ON']
        args+=['-DCMAKE_CUDA_COMPILER='+find_tool('nvcc')]
        if arch: args+=['-DCMAKE_CUDA_ARCHITECTURES='+';'.join(arch)]
    elif hw['backend']=='metal': args+=['-DGGML_METAL=ON']
    run(args,'configure'); run(['cmake','--build',str(dest/'build'),'--parallel',str(jobs or max(1,min(8,hw['threads'] or 1,(hw['available_ram_mib'] or hw['ram_mib'] or 2048)//2048)))],'build')
    return binaries(root,str(dest/'build/bin'))

def help_text(binary): return subprocess.run([binary,'--help'],capture_output=True,text=True,timeout=20).stdout

def require(help, flags):
    for flag in flags:
        if flag not in help: raise RuntimeError('Runtime does not advertise required flag: '+flag)
