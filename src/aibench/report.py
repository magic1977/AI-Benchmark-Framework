import json, statistics
from pathlib import Path

def write_json(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n'); tmp.replace(path)
def render(folder):
    data=json.loads((folder/'summary.json').read_text()); manifest=json.loads((folder/'manifest.json').read_text()); hw=json.loads((folder/'hardware.json').read_text())
    lines=['# AI Benchmark Report','',f"Status: **{data['status']}**",'',f"Backend: {hw['backend']} | CPU: {hw['cpu']} | GPU: {', '.join(g['name'] for g in hw['gpus']) or hw['machine']}",f"Model SHA256: `{manifest.get('sha256','unavailable')}`",f"Runtime: `{manifest.get('runtime_version','unavailable')}`",'', '## API inference','', '| Slots | Repeat | Prompt tokens | Output tokens | Sum TG (tok/s) | Wall TG (tok/s) | Wall seconds | Status |','|---:|---:|---:|---:|---:|---:|---:|---|']
    for r in data.get('api',[]):
        lines.append('| '+' | '.join(str(r.get(k,'N/A')) for k in ('slots','repeat','prompt_tokens','output_tokens','sum_tg','wall_tg','seconds','status'))+' |')
    rate=manifest.get('configuration',{}).get('hourly_rate')
    if rate is not None:
        lines+=['','### Estimated generation cost (batch only)','', '| Slots | Repeat | Cost per million tokens |','|---:|---:|---:|']
        for r in data.get('api',[]):
            if r.get('wall_tg',0)>0 and r.get('status')=='PASS': lines.append(f"| {r['slots']} | {r['repeat']} | {rate*1e6/(3600*r['wall_tg']):.4f} {manifest.get('currency','')} |")
    lines+=['','## Synthetic benchmarks','', '| PP tokens | TG tokens | Mean tok/s | Stddev |','|---:|---:|---:|---:|']
    for r in data.get('synthetic',[]): lines.append('| '+' | '.join(str(r.get(k,'N/A')) for k in ('n_prompt','n_gen','avg_ts','stddev_ts'))+' |')
    lines+=['','## Rental / telemetry','',f"Elapsed seconds: {data.get('elapsed_seconds','N/A')}",f"Estimated rental cost: {data.get('rental_cost','N/A')} {manifest.get('currency','')}",f"Peak sampled GPU power (W, per device): {data.get('peak_gpu_power_w','N/A')}",f"Peak sampled GPU temperature (C, per device): {data.get('peak_gpu_temp_c','N/A')}",'','GPU telemetry is sampled, not whole-system power. No provider shutdown is performed.','', '## Errors / limitations','']
    lines.extend('- '+str(x) for x in data.get('errors',[])); lines+=['- API throughput is not autonomous-agent quality. Synthetic PG combines prompt and generation.','- Raw commands, manifests, responses and telemetry are retained locally.','- TTFT, architecture-specific KV estimator, MLX/vLLM and agentic quality suites are not implemented in v0.1.']
    (folder/'report.md').write_text('\n'.join(lines)+'\n')
