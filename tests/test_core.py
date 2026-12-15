import json, tempfile, unittest, argparse
from pathlib import Path
from aibench.hardware import estimate,capacity
from aibench.models import groups,sha
from aibench.report import render,write_json
from aibench.cli import validate,port_free
class Core(unittest.TestCase):
    def test_fit(self):
        hw={'backend':'cuda','gpus':[{'index':0,'free_mib':24000}]}
        self.assertEqual(estimate(10*1024**3,hw,4096)['status'],'candidate')
        self.assertEqual(estimate(30*1024**3,hw,4096)['status'],'weights exceed capacity')
        self.assertEqual(estimate(20*1024**3,hw,131072)['status'],'uncertain')
    def test_mac(self): self.assertEqual(capacity({'backend':'metal','ram_mib':65536}),42598)
    def test_shards(self):
        meta={'id':'owner/model','sha':'a'*40,'siblings':[{'rfilename':'q4-00001-of-00002.gguf','size':10},{'rfilename':'q4-00002-of-00002.gguf','size':20},{'rfilename':'q8-00001-of-00002.gguf','size':30},{'rfilename':'mmproj.gguf','size':3}]}
        result=groups(meta); self.assertEqual(len(result),1); self.assertEqual(result[0]['size'],30)
    def test_report(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); write_json(p/'summary.json',{'status':'PARTIAL','api':[{'slots':4,'wall_tg':100}],'errors':['OOM']}); write_json(p/'manifest.json',{}); write_json(p/'hardware.json',{'backend':'cpu','cpu':'test','gpus':[],'machine':'x86'}); render(p); self.assertIn('OOM',(p/'report.md').read_text()); self.assertIn('PARTIAL',(p/'report.md').read_text())
    def test_sha(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x'; p.write_bytes(b'abc'); self.assertEqual(sha(p),'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad')
    def test_port(self): self.assertGreater(port_free(),0)
    def test_budget(self):
        a=argparse.Namespace(max_minutes=1,repeats=1,context=4096,output_tokens=100,threads=1,request_timeout=2,gpu_layers=0,slots=[1],long_prompts=[128],hourly_rate=None,budget=1)
        with self.assertRaises(ValueError): validate(a)
if __name__=='__main__': unittest.main()
