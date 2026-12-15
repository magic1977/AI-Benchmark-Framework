import json, os, re, hashlib, shutil, urllib.request, urllib.parse
from pathlib import Path
from .hardware import estimate
BASE='https://huggingface.co/api/models'
def get(url):
    headers={'User-Agent':'aibench/0.1'}
    if os.environ.get('HF_TOKEN'): headers['Authorization']='Bearer '+os.environ['HF_TOKEN']
    with urllib.request.urlopen(urllib.request.Request(url,headers=headers),timeout=30) as r: return json.load(r)
def info(repo,revision='main'):
    if not re.fullmatch(r'[\w.-]+/[\w.-]+',repo): raise ValueError('Expected OWNER/REPO')
    return get(f'{BASE}/{repo}/revision/{urllib.parse.quote(revision,safe="")}?blobs=true')
def groups(meta):
    result={}
    for item in meta.get('siblings',[]):
        name=item['rfilename']; size=item.get('size')
        if Path(name).is_absolute() or '..' in Path(name).parts: continue
        if not name.lower().endswith('.gguf') or 'mmproj' in name.lower() or not isinstance(size,int): continue
        key=re.sub(r'-\d{5}-of-\d{5}\.gguf$','.gguf',name)
        result.setdefault(key,[]).append(item)
    out=[]
    for key,items in result.items():
        items.sort(key=lambda x:x['rfilename']); match=re.search(r'-\d{5}-of-(\d{5})\.gguf$',items[0]['rfilename'])
        if match and len(items)!=int(match[1]): continue
        out.append(dict(repo=meta.get('id') or meta.get('modelId'),revision=meta['sha'],file=items[0]['rfilename'],files=[x['rfilename'] for x in items],size=sum(x['size'] for x in items),licence=(meta.get('cardData') or {}).get('license','unknown'),gated=bool(meta.get('gated')),hashes={x['rfilename']:(x.get('lfs') or {}).get('sha256') for x in items}))
    return out

def discover(family,hw,context,gpu=0,limit=8):
    hits=get(BASE+'?'+urllib.parse.urlencode(dict(search=family,filter='gguf',sort='downloads',direction=-1,limit=limit)))
    result=[]
    for hit in hits:
        try:
            for g in groups(info(hit['id'])):
                g.update(estimate(g['size'],hw,context,gpu)); result.append(g)
        except (OSError,ValueError,KeyError) as e: print('Metadata unavailable:',hit.get('id'),type(e).__name__)
    return sorted(result,key=lambda x:(x['status']!='candidate',-x['size']))
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
    return h.hexdigest()
def download(g,root,run):
    dest=root/g['repo'].replace('/','--')/g['revision']; dest.mkdir(parents=True,exist_ok=True)
    if shutil.disk_usage(dest).free < g['size'] and not all((dest/f).is_file() for f in g['files']): raise RuntimeError('Insufficient disk space (conservative check)')
    hf=shutil.which('hf')
    if not hf: raise RuntimeError('Install huggingface_hub in your venv: python3 -m pip install huggingface_hub')
    run([hf,'download',g['repo'],*g['files'],'--revision',g['revision'],'--local-dir',str(dest)],'download')
    for file in g['files']:
        expected=g['hashes'].get(file)
        if expected and sha(dest/file)!=expected: raise RuntimeError('SHA256 mismatch: '+file)
    return dest/g['file']
