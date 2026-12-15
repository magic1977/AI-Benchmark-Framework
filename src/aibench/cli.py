import argparse, concurrent.futures, datetime, json, os, shlex, shutil, signal, socket, subprocess, sys, threading, time, urllib.request, uuid, csv, re
from pathlib import Path
from .hardware import detect, estimate
from .models import discover, info, groups, download, sha
from .runtime import binaries, install, help_text, require
from .report import write_json, render
ROOT=Path(os.environ.get('AIBENCH_ROOT',Path(__file__).resolve().parents[2]))
CAT=json.loads((ROOT/'catalog/models.json').read_text())
PROMPT='Write a comprehensive technical guide to deploying PostgreSQL in Docker with backups, monitoring and disaster recovery.'

def http(port,path,payload=None,timeout=30):
    req=urllib.request.Request(f'http://127.0.0.1:{port}{path}',data=None if payload is None else json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=timeout) as r: return json.load(r)
def port_free():
    with socket.socket() as s: s.bind(('127.0.0.1',0)); return s.getsockname()[1]
def stop(p):
    if p and p.poll() is None:
        p.terminate()
        try: p.wait(timeout=5)
        except subprocess.TimeoutExpired: p.kill(); p.wait()
class Session:
    def __init__(self,a,hw):
        self.a=a; self.hw=hw; self.start=time.monotonic(); seconds=a.max_minutes*60
        if a.budget is not None: seconds=min(seconds,a.budget/a.hourly_rate*3600)
        self.deadline=self.start+seconds; self.folder=Path(a.output).expanduser().resolve()/(datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid.uuid4().hex[:8]); self.folder.mkdir(parents=True)
        self.data={'status':'RUNNING','api':[],'synthetic':[],'errors':[]}; self.manifest={'configuration':vars(a),'currency':a.currency,'workload':PROMPT,'seed_policy':'42 + request index','temperature':0.0,'context_policy':'fixed total context; nominal per-slot context = total/slots'}
        self.env=os.environ.copy()
        if hw['backend']=='cuda': self.env['CUDA_VISIBLE_DEVICES']=next(g['uuid'] for g in hw['gpus'] if g['index']==a.gpu)
        self.monitor=None; self.log=None; write_json(self.folder/'hardware.json',hw); self.save()
    def remaining(self):
        r=self.deadline-time.monotonic()
        if r<=0: raise TimeoutError('Local time/budget limit reached; terminate rented instance yourself')
        return r
    def save(self):
        write_json(self.folder/'manifest.json',self.manifest); write_json(self.folder/'summary.json',self.data); render(self.folder)
    def record(self,args):
        with (self.folder/'commands.log').open('a') as f: f.write(shlex.join(map(str,args))+'\n')
    def run(self,args,name):
        self.record(args); print('Running:',name,flush=True)
        with (self.folder/(name+'.stdout')).open('w') as out,(self.folder/(name+'.stderr')).open('w') as err:
            p=subprocess.Popen(args,stdout=out,stderr=err,env=self.env,start_new_session=True)
            try:
                code=p.wait(timeout=self.remaining())
            except BaseException:
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGTERM)
                    try: p.wait(timeout=5)
                    except subprocess.TimeoutExpired: os.killpg(p.pid,signal.SIGKILL); p.wait()
                raise
            finally:
                with (self.folder/'commands.log').open('a') as f: f.write(f'# exit {p.returncode}\n')
        if code: raise RuntimeError(f'{name} exited {code}; see logs')
        return (self.folder/(name+'.stdout')).read_text()
    def monitor_start(self):
        if self.hw['backend']!='cuda': return
        self.log=(self.folder/'gpu.csv').open('w'); args=['nvidia-smi','-i',str(self.a.gpu),'--query-gpu=timestamp,index,power.draw,temperature.gpu,utilization.gpu,memory.used,clocks.sm','--format=csv,nounits','-lms','500']; self.record(args)
        self.monitor=subprocess.Popen(args,stdout=self.log,stderr=subprocess.DEVNULL)
    def monitor_end(self):
        stop(self.monitor)
        if self.log: self.log.close()
        path=self.folder/'gpu.csv'
        if path.exists():
            power=[]; temp=[]
            with path.open() as f:
                for r in list(csv.reader(f))[1:]:
                    try: power.append(float(r[2])); temp.append(float(r[3]))
                    except (ValueError,IndexError): pass
            if power: self.data['peak_gpu_power_w']=max(power)
            if temp: self.data['peak_gpu_temp_c']=max(temp)
    def synthetic(self,bin,model):
        h=help_text(bin); require(h,['-ngl','-fa','-ctk','-ctv','-p','-n','-r','-o'])
        a=self.a; common=[bin,'-m',str(model),'-ngl',str(a.gpu_layers),'-fa','1','-ctk',a.cache,'-ctv',a.cache,'-t',str(a.threads),'-r',str(a.repeats),'-o','json']
        if a.suite in ('quick','full','synthetic'):
            p='512,2048' if a.suite=='quick' else '512,2048,4096,8192,16384'; n='512' if a.suite=='quick' else '512,1024'
            rows=json.loads(self.run(common+['-p',p,'-n',n],'synthetic')); self.data['synthetic'].extend(rows); self.save()
        if a.suite in ('full','long-context'):
            require(h,['-pg'])
            for n in a.long_prompts:
                if n+a.output_tokens>a.context: self.data['errors'].append(f'SKIP PG {n}: exceeds configured context'); continue
                try: self.data['synthetic'].extend(json.loads(self.run(common+['-p','0','-n','0','-pg',f'{n},{a.output_tokens}'],f'pg-{n}')))
                except (RuntimeError,ValueError) as e: self.data['errors'].append(str(e)); self.save(); break
                self.save()
    def api(self,bin,model,slots):
        a=self.a; h=help_text(bin); require(h,['--ctx-size','--parallel','--flash-attn','--cache-type-k','--cache-type-v','--host','--port','--n-gpu-layers','--alias'])
        if a.context//slots < a.output_tokens+128: self.data['errors'].append(f'SKIP {slots}: nominal context too small'); return
        port=port_free(); args=[bin,'-m',str(model),'--alias','benchmark','--n-gpu-layers',str(a.gpu_layers),'--ctx-size',str(a.context),'--parallel',str(slots),'--flash-attn','on','--cache-type-k',a.cache,'--cache-type-v',a.cache,'--threads',str(a.threads),'--host','127.0.0.1','--port',str(port)]
        if '--fit' in h and re.search(r'--fit\s+\[?on\|off',h): args+=['--fit','off']
        self.record(args); folder=self.folder/f'api-{slots}'; folder.mkdir(); begin=time.monotonic()
        with (folder/'server.log').open('w') as log:
            p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env=self.env)
            try:
                while True:
                    if p.poll() is not None: raise RuntimeError(f'Server exited {p.returncode}, slots={slots}')
                    if time.monotonic()-begin>180: raise TimeoutError('Server startup >180s')
                    self.remaining()
                    try:
                        if http(port,'/health',timeout=2).get('status')=='ok': break
                    except (OSError,ValueError): pass
                    time.sleep(.5)
                self.manifest.setdefault('server_start_seconds',{})[str(slots)]=round(time.monotonic()-begin,3)
                def request(i,rep,warm=False):
                    payload={'model':'benchmark','messages':[{'role':'user','content':f'Task {i}: '+PROMPT}], 'max_tokens':16 if warm else a.output_tokens,'temperature':0.0,'seed':42+i,'stream':False,'cache_prompt':False,'timings_per_token':True}
                    result=http(port,'/v1/chat/completions',payload,timeout=min(self.remaining(),a.request_timeout)); write_json(folder/f'{rep}-{i}.json',result); return result
                request(0,'warmup',True)
                for rep in range(1,a.repeats+1):
                    self.remaining(); start=time.monotonic(); results=[]; errors=[]
                    with concurrent.futures.ThreadPoolExecutor(max_workers=slots) as ex:
                        futures=[ex.submit(request,i,rep) for i in range(1,slots+1)]
                        for f in concurrent.futures.as_completed(futures):
                            try: results.append(f.result())
                            except Exception as e: errors.append(str(e))
                    elapsed=time.monotonic()-start; tokens=sum(r.get('usage',{}).get('completion_tokens',0) for r in results); prompts=sum(r.get('usage',{}).get('prompt_tokens',0) for r in results); tgs=[r.get('timings',{}).get('predicted_per_second') for r in results]; status='PASS' if len(results)==slots and all(r.get('usage',{}).get('completion_tokens',0)>0 and r.get('choices') for r in results) else 'PARTIAL'
                    row=dict(slots=slots,repeat=rep,prompt_tokens=prompts,output_tokens=tokens,sum_tg=round(sum(tgs),3) if tgs and all(isinstance(t,(int,float)) for t in tgs) else None,wall_tg=round(tokens/elapsed,3),seconds=round(elapsed,3),status=status,finish_reasons=[r.get('choices',[{}])[0].get('finish_reason') for r in results],completed=len(results)); self.data['api'].append(row); self.data['errors'].extend(errors); self.save(); print(row,flush=True)
            finally: stop(p)

def validate(a):
    if a.max_minutes<=0 or a.repeats<1 or a.context<256 or a.output_tokens<1 or a.threads<1 or a.request_timeout<=0 or a.gpu_layers<0 or any(s<1 or s>128 for s in a.slots) or any(n<1 for n in a.long_prompts): raise ValueError('Invalid numeric limits')
    if a.hourly_rate is not None and a.hourly_rate<0: raise ValueError('Invalid hourly rate')
    if a.budget is not None and (a.budget<=0 or not a.hourly_rate or a.hourly_rate<=0): raise ValueError('Positive budget requires positive hourly rate')

def execute(a):
    validate(a); hw=detect(ROOT)
    if hw['backend']=='cuda' and a.gpu not in [g['index'] for g in hw['gpus']]: raise ValueError('GPU index not detected')
    if hw['backend']=='cpu' and not a.allow_cpu: raise RuntimeError('No supported GPU detected; use --allow-cpu explicitly for CPU benchmark')
    if hw['backend']=='cpu': a.gpu_layers=0
    if a.profile:
        profile=CAT['profiles'][a.profile]; a.repo=profile['repo']; a.file=profile['file']; a.revision=profile['revision']
    g=None
    if a.repo:
        if not a.file: raise ValueError('--repo requires --file')
        matches=[x for x in groups(info(a.repo,a.revision)) if a.file in x['files']]
        if len(matches)!=1: raise RuntimeError('Exact GGUF with known size not found')
        g=matches[0];
        if not re.fullmatch(r'[0-9a-fA-F]{40}',g['revision']): raise RuntimeError('Hub did not return immutable SHA')
        size=g['size']; print(json.dumps(g,indent=2))
    else:
        model=Path(a.model).expanduser().resolve()
        if not model.is_file() or model.suffix.lower()!='.gguf': raise ValueError('Existing GGUF required')
        size=model.stat().st_size
        m=re.match(r'(.+)-\d{5}-of-(\d{5})\.gguf$',model.name)
        if m:
            files=sorted(model.parent.glob(m[1]+'-*-of-'+m[2]+'.gguf'))
            if len(files)!=int(m[2]) or model!=files[0]: raise ValueError('Select first shard and ensure all shards exist')
            size=sum(f.stat().st_size for f in files)
    fit=estimate(size,hw,a.context,a.gpu); print('Memory estimate:',fit)
    if fit['status']!='candidate' and not a.allow_uncertain: raise RuntimeError('Fit not established; reduce context/free memory or explicitly use --allow-uncertain')
    print('Plan:',a.suite,'slots:',a.slots,'context:',a.context,'repeats:',a.repeats,'deadline minutes:',a.max_minutes)
    bins=binaries(ROOT,a.bin_dir)
    if len(bins)!=2 and not a.install_revision: raise RuntimeError('Missing llama.cpp binaries. Specify --bin-dir or --install-revision COMMIT (prerequisites required).')
    if not a.yes and input('Proceed with model/runtime/benchmark? [y/N] ').lower()!='y': return
    s=Session(a,hw); print('Results:',s.folder,flush=True)
    try:
        if len(bins)!=2: bins=install(ROOT,hw,a.install_revision,s.run)
        s.manifest['runtime_version']=s.run([bins['llama-server'],'--version'],'version')+(s.folder/'version.stderr').read_text(); s.manifest['runtime_binaries']=bins
        if g: model=download(g,ROOT/'models',s.run); s.manifest['remote_artifact']=g; files=[ROOT/'models'/g['repo'].replace('/','--')/g['revision']/f for f in g['files']]
        elif not m: files=[model]
        s.manifest['sha256']={f.name:sha(f) for f in files}; s.manifest['model']=model.name; s.save(); s.monitor_start()
        if a.suite in ('quick','full','synthetic','long-context'): s.synthetic(bins['llama-bench'],model)
        if a.suite in ('quick','full','concurrency'):
            for slots in ([1] if a.suite=='quick' else a.slots):
                try: s.api(bins['llama-server'],model,slots)
                except (RuntimeError,OSError,ValueError) as e: s.data['errors'].append(str(e)); s.save(); break
        s.data['status']='FAILED' if not (s.data['api'] or s.data['synthetic']) else 'PARTIAL' if s.data['errors'] or any(r['status']!='PASS' for r in s.data['api']) else 'PASS'
    except (Exception,KeyboardInterrupt) as e:
        s.data['errors'].append(type(e).__name__+': '+str(e)); s.data['status']='PARTIAL' if s.data['api'] or s.data['synthetic'] else 'FAILED'
    finally:
        s.monitor_end(); s.data['elapsed_seconds']=round(time.monotonic()-s.start,3)
        if a.hourly_rate is not None: s.data['rental_cost']=round(a.hourly_rate*s.data['elapsed_seconds']/3600,6)
        s.save(); print('Report:',s.folder/'report.md'); print('Status:',s.data['status'])
    return 0 if s.data['status']=='PASS' else 1

def main():
    parser=argparse.ArgumentParser(description='Universal LLM benchmark v0.1 (llama.cpp)'); sub=parser.add_subparsers(dest='cmd'); sub.add_parser('detect'); models=sub.add_parser('models'); models.add_argument('--family',default='Qwen'); models.add_argument('--discover',action='store_true'); models.add_argument('--recommend',action='store_true'); models.add_argument('--context',type=int,default=32768); models.add_argument('--slots',type=int,default=1); models.add_argument('--gpu',type=int,default=0); models.add_argument('--limit',type=int,default=8)
    p=sub.add_parser('run'); choice=p.add_mutually_exclusive_group(required=True); choice.add_argument('--model'); choice.add_argument('--repo'); choice.add_argument('--profile',choices=CAT['profiles']); p.add_argument('--file'); p.add_argument('--revision',default='main'); p.add_argument('--suite',choices=['quick','full','synthetic','long-context','concurrency'],default='quick'); p.add_argument('--context',type=int,default=131072); p.add_argument('--slots',type=lambda x:[int(i) for i in x.split(',')],default=[1,4,8,16,32]); p.add_argument('--long-prompts',type=lambda x:[int(i) for i in x.split(',')],default=[8192,16384,32768,65536,114688]); p.add_argument('--output-tokens',type=int,default=2048); p.add_argument('--repeats',type=int,default=3); p.add_argument('--cache',default='q8_0'); p.add_argument('--threads',type=int,default=12); p.add_argument('--gpu',type=int,default=0); p.add_argument('--gpu-layers',type=int,default=99); p.add_argument('--allow-uncertain',action='store_true'); p.add_argument('--allow-cpu',action='store_true'); p.add_argument('--bin-dir'); p.add_argument('--install-revision'); p.add_argument('--output',default=str(ROOT/'results')); p.add_argument('--max-minutes',type=float,default=60); p.add_argument('--request-timeout',type=float,default=300); p.add_argument('--hourly-rate',type=float); p.add_argument('--currency',default='GBP'); p.add_argument('--budget',type=float); p.add_argument('--yes',action='store_true'); r=sub.add_parser('report'); r.add_argument('--run',required=True); c=sub.add_parser('compare'); c.add_argument('--runs',nargs='+',required=True)
    a=parser.parse_args()
    if not a.cmd:
        print(json.dumps(detect(ROOT),indent=2)); print('1. Local GGUF\n2. Discover and choose model\n3. GLM reference\n0. Exit'); selection=input('Choice: ').strip()
        if selection=='0': return 0
        if selection=='1': args=['run','--model',input('GGUF path: ').strip()]
        elif selection=='2':
            family=input('Family (GLM/Qwen/DeepSeek/Llama/Gemma/Mistral/GPT-OSS): '); rows=discover(family,detect(ROOT),32768); rows=[r for r in rows if r['status']=='candidate'][:20]
            if not rows: raise RuntimeError('No candidate found; try custom repo/file')
            for i,r in enumerate(rows,1): print(i,r['repo'],r['file'],r['weights_mib'],'MiB',r['licence'])
            i=int(input('Model number: '));
            if not 1<=i<=len(rows): raise ValueError('Invalid choice')
            row=rows[i-1]; args=['run','--repo',row['repo'],'--file',row['file'],'--revision',row['revision']]
        elif selection=='3': args=['run','--profile','glm-q4-reference']
        else: raise ValueError('Invalid choice')
        args+=['--suite',input('Suite [quick/full/synthetic/long-context/concurrency]: ').strip() or 'quick','--context',input('Total context [32768]: ').strip() or '32768']; 
        if len(binaries(ROOT))!=2:
            revision=input('Pinned llama.cpp commit to build (requires toolchain): ').strip()
            if revision: args+=['--install-revision',revision]
        a=parser.parse_args(args)
    if a.cmd=='detect': print(json.dumps(detect(ROOT),indent=2)); return 0
    if a.cmd=='models':
        if a.context<1 or a.slots<1 or not 1<=a.limit<=30: raise ValueError('Invalid discovery bounds')
        print(json.dumps(discover(a.family,detect(ROOT),a.context*a.slots,a.gpu,a.limit),indent=2)); return 0
    if a.cmd=='report': render(Path(a.run)); return 0
    if a.cmd=='compare':
        baseline=None
        for folder in map(Path,a.runs):
            m=json.loads((folder/'manifest.json').read_text()); s=json.loads((folder/'summary.json').read_text()); key=(m.get('sha256'),m.get('runtime_version'),m.get('workload'),{k:m['configuration'].get(k) for k in ('context','slots','cache','output_tokens','repeats','suite','threads','gpu_layers','long_prompts')})
            if baseline is None: baseline=key
            print(folder,'REFERENCE SETTINGS MATCH' if key==baseline else 'DIFFERENT CONFIGURATION — not controlled comparison',s['status'])
            for row in s['api']: print(row['slots'],row['repeat'],row['wall_tg'],'tok/s wall')
        return 0
    return execute(a)
if __name__=='__main__':
    try: sys.exit(main() or 0)
    except (ValueError,RuntimeError,OSError,KeyError) as e: print('ERROR:',e,file=sys.stderr); sys.exit(1)
