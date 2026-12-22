"""Extract validated MNN operations into backend-specific textual skeletons."""
import hashlib
import json
import subprocess
import sys
from weave import ROOT, render, validate_family

SOURCE=ROOT.parent/'gpu/mnn-ops'
SECTIONS={
 'gemm_prefill':('matmul_local_buf.cl',[(37,46,'resources'),(48,56,'initialize'),(62,94,'prepare_inputs'),(95,151,'multiply_accumulate'),(156,166,'output')]),
 'gemm_decode':('matmul_buf.cl',[(22,27,'indices'),(28,41,'initialize'),(43,61,'prepare_inputs'),(63,304,'multiply_accumulate'),(307,353,'output')]),
 'fa_decode':('attention_flash_decode_partial_buf.cl',[(257,268,'resources'),(269,291,'prepare_inputs'),(293,407,'qk_softmax'),(409,463,'partial_output')]),
 'fa_decode_reduce':('attention_flash_decode_reduce_buf.cl',[(204,218,'initialize'),(219,244,'merge'),(245,254,'output')]),
}

def main():
    report=json.loads((SOURCE/'report.json').read_text())
    provenance=json.loads((SOURCE/'sources.json').read_text())
    support=ROOT/'support/opencl/mnn-ops'
    support.mkdir(parents=True,exist_ok=True)
    for name in ('LICENSE.txt','sources.json'):
        (support/name).write_bytes((SOURCE/name).read_bytes())
    for entry,(filename,sections) in SECTIONS.items():
        gate='fa_decode' if entry=='fa_decode_reduce' else entry
        cases=[c for c in report['cases'] if c['entry']==gate]
        assert cases and all(c['status']=='PASS' for c in cases)
        raw=(SOURCE/filename).read_bytes(); digest=hashlib.sha256(raw).hexdigest()
        assert digest==provenance['files'][filename]['sha256']
        lines=raw.decode().splitlines(keepends=True); template=[]; bindings={}; ranges={}; cursor=0
        directory=ROOT/'blocks/opencl'/entry; directory.mkdir(parents=True,exist_ok=True)
        for start,end,slot in sections:
            template.extend(lines[cursor:start-1]); template.append('{{block:'+slot+'}}\n')
            (directory/(slot+'.cl')).write_text(''.join(lines[start-1:end]))
            bindings[slot]=f'opencl/{entry}/{slot}.cl'; ranges[slot]=[start,end]; cursor=end
        template.extend(lines[cursor:]); (ROOT/f'skeletons/opencl/{entry}.cl.tmpl').write_text(''.join(template))
        recipe=dict(name='opencl.'+entry,language='opencl-c',skeleton=f'opencl/{entry}.cl.tmpl',bindings=bindings,
                    source='gpu/mnn-ops/'+filename,source_sha256=digest,source_lines=ranges,
                    mnn_commit=provenance['mnn_commit'],evidence='gpu/mnn-ops/report.json',
                    license='support/opencl/mnn-ops/LICENSE.txt',
                    precision='FP16 FLOAT storage; FP32 COMPUTE_FLOAT; local GEMM half4 dot then float accumulation',
                    companion_recipe='opencl_fa_decode_reduce.json' if entry=='fa_decode' else None)
        path=ROOT/f'recipes/opencl_{entry}.json'; path.write_text(json.dumps(recipe,indent=2)+'\n')
        assert render(path).encode()==raw
        if entry=='fa_decode_reduce': continue
        hexrecipe=json.loads((ROOT/f'recipes/{entry}.json').read_text())
        # Shared roles group slots; neither role ordering nor text is portable.
        stages=['prepare','compute','output']
        os=list(bindings)
        hstages={
            'gemm_prefill':{'prepare':['prepare_activation','prepare_weight','allocate_buffers'],'compute':['submit_gemm'],'output':['store_output']},
            'gemm_decode':{'prepare':['partition_rows','prepare_input'],'compute':['dot_pair'],'output':['reduce_store']},
            'fa_decode':{'prepare':['qk32','init_state','allocate_buffers'],'compute':['compute_qk','apply_mask','softmax_update','pv_update'],'output':['normalize_store']},
        }[entry]
        family=dict(family=entry,contract='Semantic roles only; backend skeleton owns order, barriers, loops and lifetimes. No portable textual schedule.',stages=stages,backends={
            'hexagon':dict(recipe=entry+'.json',structure='Existing TileLang H DSP source',stages=hstages),
            'opencl':dict(recipe=f'opencl_{entry}.json',structure='Unchanged MNN OpenCL source; FA split requires companion reduce recipe',stages={'prepare':os[:2],'compute':os[2:-1],'output':[os[-1]]})})
        fp=ROOT/f'families/{entry}.json'; fp.write_text(json.dumps(family,indent=2)+'\n'); validate_family(fp)
        output=ROOT/f'results/opencl_{entry}.cl'
        subprocess.run([sys.executable,str(ROOT/'weave.py'),'render','--family',entry,'--backend','opencl','-o',str(output)],check=True)
        assert output.read_bytes()==raw

if __name__=='__main__': main()
