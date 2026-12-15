import os, platform, shutil, subprocess, re
from pathlib import Path

def command(args):
    try: return subprocess.check_output(args, stderr=subprocess.DEVNULL, text=True, timeout=10).strip()
    except (OSError, subprocess.SubprocessError): return None

def detect(path='.'):
    system=platform.system(); gpus=[]
    raw=command(['nvidia-smi','--query-gpu=index,name,uuid,memory.total,memory.free,driver_version,compute_cap','--format=csv,noheader,nounits'])
    if raw:
        import csv
        for row in csv.reader(raw.splitlines(),skipinitialspace=True):
            if len(row)==7:
                try: gpus.append(dict(index=int(row[0]),name=row[1],uuid=row[2],total_mib=int(row[3]),free_mib=int(row[4]),driver=row[5],compute_cap=row[6]))
                except ValueError: pass
    ram=available=None
    if system=='Linux':
        m=dict(re.findall(r'^(\w+):\s+(\d+) kB',Path('/proc/meminfo').read_text(),re.M)); ram=int(m['MemTotal'])//1024; available=int(m['MemAvailable'])//1024
        try:
            limit=Path('/sys/fs/cgroup/memory.max').read_text().strip(); used=int(Path('/sys/fs/cgroup/memory.current').read_text());
            if limit!='max': ram=min(ram,int(limit)//1048576); available=max(0,min(available,(int(limit)-used)//1048576))
        except (OSError,ValueError): pass
    elif system=='Darwin':
        v=command(['sysctl','-n','hw.memsize']); ram=int(v)//1048576 if v else None
    backend='cuda' if gpus else 'metal' if system=='Darwin' and platform.machine()=='arm64' else 'cpu'
    cpu=command(['sysctl','-n','machdep.cpu.brand_string']) if system=='Darwin' else None
    if system=='Linux':
        match=re.search(r'^model name\s*:\s*(.*)',Path('/proc/cpuinfo').read_text(),re.M); cpu=match[1] if match else platform.machine()
    return dict(system=system,release=platform.release(),machine=platform.machine(),wsl='microsoft' in platform.release().lower(),cpu=cpu,threads=os.cpu_count(),ram_mib=ram,available_ram_mib=available,backend=backend,gpus=gpus,toolkit=command(['nvcc','--version']),disk_free_bytes=shutil.disk_usage(path).free,apple_memory_pressure=command(['memory_pressure','-Q']) if backend=='metal' else None)

def capacity(hw, gpu=0):
    if hw['backend']=='cuda': return next(x['free_mib'] for x in hw['gpus'] if x['index']==gpu)
    if hw['backend']=='metal': return int((hw['ram_mib'] or 0)*.65)
    return hw['available_ram_mib'] or 0

def estimate(size, hw, context, gpu=0):
    cap=capacity(hw,gpu); weights=size/1048576
    # deliberately conservative heuristic, not architecture-specific KV calculation
    reserve=max(1536,cap*.10); kv=context*0.125
    need=weights+reserve+kv
    return dict(weights_mib=round(weights),estimated_mib=round(need),capacity_mib=cap,status='candidate' if need<=cap else 'uncertain' if weights<cap else 'weights exceed capacity',note='Heuristic only; KV 128 KiB/token placeholder; startup validation required')
