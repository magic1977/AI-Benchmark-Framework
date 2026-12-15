"""Opt-in Linux dependency setup. Never installs a host GPU driver."""
import argparse
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

def run(args):
    print("+", shlex.join(args), flush=True)
    subprocess.run(args, check=True, timeout=1800)

def distro():
    try:
        return dict(line.split("=",1) for line in Path("/etc/os-release").read_text().splitlines() if "=" in line)
    except OSError:
        return {}

def find_tool(name):
    p=shutil.which(name)
    if p: return p
    paths=list(Path("/usr/local").glob("cuda*/bin/"+name))+[Path("/opt/rocm/bin")/name]
    return next((str(p) for p in paths if p.is_file() and os.access(p,os.X_OK)),None)

def packages(backend, cuda_version=None):
    base=["build-essential","cmake","ninja-build","git","libcurl4-openssl-dev","python3-venv","ca-certificates","curl"]
    if backend=="cuda" and not find_tool("nvcc"):
        if not cuda_version or not re.fullmatch(r"\d+\.\d+",cuda_version):
            raise ValueError("Choose a driver-compatible CUDA version explicitly, e.g. --cuda-version 13.4")
        base.append("cuda-toolkit-"+cuda_version.replace(".","-"))
    if backend=="rocm" and not find_tool("hipcc"):
        base.append("rocm-hip-sdk")
    return base

def check():
    for name in ("git","cmake","ninja","cc","c++","nvcc","nvidia-smi","hipcc","rocminfo"):
        print(f"{name:15} {find_tool(name) or 'not found'}")
    print("Existing runtime locations are checked separately by the benchmark.")

def install(backend,cuda_version=None,yes=False):
    if platform.system()!="Linux" or distro().get("ID","").strip('"')!="ubuntu":
        raise RuntimeError("Automatic apt setup currently supports Ubuntu only.")
    if backend=="cuda" and not find_tool("nvidia-smi"):
        raise RuntimeError("NVIDIA driver/device not exposed. Ask provider to configure host GPU.")
    if backend=="rocm" and ("microsoft" in platform.release().lower() or not Path("/dev/kfd").exists()):
        raise RuntimeError("ROCm setup requires native Linux and provider-exposed /dev/kfd.")
    pkgs=packages(backend,cuda_version)
    prefix=[] if os.geteuid()==0 else ["sudo"]
    print("Packages:", " ".join(pkgs))
    print("Uses existing configured APT repositories; no driver installation or repository changes.")
    if not yes and input("Update APT metadata and check package plan? [y/N] ").strip().lower()!="y": return
    run(prefix+["apt-get","-o","DPkg::Lock::Timeout=120","update"])
    plan=subprocess.run(["apt-get","-s","--no-install-recommends","--no-remove","install",*pkgs],capture_output=True,text=True,check=True,timeout=120).stdout
    print(plan)
    for line in plan.splitlines():
        if line.startswith("Remv ") or re.match(r"^Inst (?:cuda-drivers|nvidia-driver|nvidia-dkms|nvidia-kernel|linux-modules-nvidia|amdgpu-dkms|amdgpu-install|linux-image|linux-headers)",line):
            raise RuntimeError("Package plan would modify host drivers/kernel or remove packages; refusing.")
    if not yes and input("Apply this package plan? [y/N] ").strip().lower()!="y": return
    run(prefix+["apt-get","-o","DPkg::Lock::Timeout=120","--no-install-recommends","--no-remove","-y","install",*pkgs])
    check()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["check","install"])
    p.add_argument("--backend",choices=["cuda","rocm","cpu"],default="cuda")
    p.add_argument("--cuda-version")
    p.add_argument("--yes",action="store_true")
    a=p.parse_args()
    try:
        if a.action=="check": check()
        else: install(a.backend,a.cuda_version,a.yes)
    except (RuntimeError,ValueError,OSError,subprocess.SubprocessError) as e:
        print("Setup failed:",e,file=sys.stderr)
        print("For missing vendor packages configure the official compatible repository first: https://docs.nvidia.com/cuda/cuda-installation-guide-linux/ or https://rocm.docs.amd.com/projects/install-on-linux/en/latest/")
        return 1
    return 0

if __name__=="__main__":
    sys.exit(main())
