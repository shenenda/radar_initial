"""Train the existing DLTS on s4 and time greedy initiation on the archived s4 scenes."""
import argparse
import csv
from dataclasses import replace
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
from statistics import mean

import torch
from dlts_model import DLTS

HERE=Path(__file__).resolve().parent
REPLAY=HERE.parent/'s4_e2e_recheck_v1'
spec=importlib.util.spec_from_file_location('s4_original_cpu_replay',REPLAY/'run.py')
bench=importlib.util.module_from_spec(spec); spec.loader.exec_module(bench)
s=bench.s
NAME=bench.NAME
DATA=bench.SRC/'data'/NAME
MODEL_DIR=HERE/'DLTS'


def read(p): return json.loads(p.read_text(encoding='utf8'))
def sha(p): return sha256(p.read_bytes()).hexdigest()


def write(path,payload):
    t=path.with_suffix('.tmp'); t.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n',encoding='utf8'); t.replace(path)


def mark(stage,**fields):
    write(HERE/'status.json',dict(condition=NAME,method='DLTS-greedy',stage=stage,pid=os.getpid(),device='cpu',
               updated_at=datetime.now(timezone.utc).isoformat(),**fields))
    print('STAGE',stage,flush=True)


def inputs():
    prior=bench.SRC/'runs'/NAME/'test_results.json'; ref=REPLAY/'results/per_scene.csv'
    paths=[prior,ref,REPLAY/'run.py',bench.SRC/'run_sweetspot.py',DATA/'train.pt',DATA/'val.pt',
           DATA/'normalization.pt',HERE/'dlts_model.py']
    assert sha(prior)==bench.REPORT_SHA and read(prior)['config']==json.loads(json.dumps(s.CONDITIONS[NAME]))
    assert sha(ref)=='0b6a8a4cc0a14cdd9ef63019846bf7fd66887661b3c6c7d7059147ac5c643728'
    return {str(p.relative_to(HERE.parent)):sha(p) for p in paths}


def check_data():
    for split,n in [('train',80000),('val',20000)]:
        z=bench.load(DATA/f'{split}.pt'); y=z['labels']; x=z['features']
        assert tuple(x.shape)==(n,6,11) and torch.isfinite(x).all()
        assert int((y==0).sum())==int((y==1).sum())==n//2


def model(): return DLTS(s.CFG.feature_dim,s.CFG.sequence_length,s.CFG.hidden_dim,s.CFG.dropout)


def greedy(net,frames,ids,threshold,lo,scale):
    # This existing baseline branch only needs a scorer and applies the common greedy selector.
    return bench.evaluate('DATCN',frames,ids,{'DATCN':net},{'DATCN':threshold},lo,scale)


def smoke():
    m=model().train(); z=bench.load(DATA/'train.pt'); x,y=z['features'][:64],z['labels'][:64]
    loss=torch.nn.functional.binary_cross_entropy_with_logits(m(x),y); assert torch.isfinite(loss)
    loss.backward(); assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
    st=bench.load(DATA/'normalization.pt'); lo=st['min']; scale=(st['max']-lo).clamp_min(1e-8)
    _,f,ids,_,_,_=s.make_scene('development',42000,'formation',250,s.CONDITIONS[NAME])
    with torch.inference_mode(): row=greedy(m.eval(),f,ids,0.5,lo,scale)
    assert row['candidates']>=row['tp']+row['fp'] and row['wall_ns']>row['candidate_ns']
    print('Smoke passed: existing DLTS, real s4 tensors, CPU backward and full greedy path.',flush=True)


def test(threshold,epoch):
    torch.set_num_threads(2)
    ck=bench.load(MODEL_DIR/'best.pt'); assert ck['epoch']==epoch
    net=model(); net.load_state_dict(ck['model']); net.eval().requires_grad_(False)
    assert sha(MODEL_DIR/'normalization.pt')==sha(DATA/'normalization.pt')
    st=bench.load(MODEL_DIR/'normalization.pt'); lo=st['min']; scale=(st['max']-lo).clamp_min(1e-8)
    cond=s.CONDITIONS[NAME]
    with (REPLAY/'results/per_scene.csv').open(newline='') as f:
        reference={(int(r['scene_index']),int(r['lam'])):(r['layout'],int(r['candidates'])) for r in csv.DictReader(f) if r['method']=='Logic'}
    layouts=['random']*40+['cross30_60_90']*30+['formation']*30
    perm=s.np.random.default_rng(s.SEED+99000).permutation(len(layouts))
    cases=[(10000+i,layouts[int(j)],l) for l in s.LAMBDAS for i,j in enumerate(perm)]
    assert len(reference)==len(cases)==500 and set(reference)=={(i,l) for i,_,l in cases}
    def run_case(idx,layout,lam):
        frames,ids=bench.measurements(idx,layout,lam,cond)
        r=greedy(net,frames,ids,threshold,lo,scale)
        assert reference[idx,lam]==(layout,r['candidates'])
        return dict(method='DLTS-greedy',scene_index=idx,layout=layout,lam=lam,**r)
    rows=[]
    with torch.inference_mode():
        for case in cases[:10]: run_case(*case)
        for j,case in enumerate(cases,1):
            rows.append(run_case(*case))
            if j%100==0: print(f'{j}/500 paired s4 scenes complete',flush=True)
    assert len(rows)==len({(r['scene_index'],r['lam']) for r in rows})==500
    by={lam:bench.summarize([r for r in rows if r['lam']==lam]) for lam in s.LAMBDAS}
    assert all(x['scenes']==100 for x in by.values())
    pooled=bench.summarize(rows); avg={k:mean(v[k] for v in by.values()) for k in ('Pt','Pf','F1','Ta_s')}
    out=HERE/'results'; out.mkdir(exist_ok=False)
    with (out/'per_scene.csv').open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    write(out/'summary.json',dict(method='DLTS-greedy',condition=NAME,device='cpu',evaluation_threads=2,best_epoch=epoch,
             threshold=threshold,threshold_split='frontend_validation',test_scenes=500,scene_reference_sha256=sha(REPLAY/'results/per_scene.csv'),
             all_candidate_counts_matched=True,by_lambda=by,pooled=pooled,equal_lambda=avg))
    return avg


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--smoke',action='store_true'); a=p.parse_args()
    torch.set_num_threads(2 if a.smoke else 4); torch.set_num_interop_threads(1)
    hashes=inputs(); check_data()
    if a.smoke: smoke(); return
    if MODEL_DIR.exists() or (HERE/'results').exists() or (HERE/'status.json').exists(): raise FileExistsError('Output already exists')
    try:
        mark('DLTS_training')
        cfg=replace(s.CFG,epochs=120,early_stop_patience=20,radar_range_m=float(s.CFG.radar_range_m))
        write(HERE/'run_config.json',dict(frontend=cfg.to_dict(),training_threads=4,evaluation_threads=2,initialization='random',
                 training_device='cpu',inference_device='cpu',candidate_threshold_selection='validation F1',input_sha256=hashes))
        s.train_model('DLTS',DLTS,cfg,DATA,MODEL_DIR,'cpu')
        best=bench.load(MODEL_DIR/'best.pt'); hist=read(MODEL_DIR/'history.json'); epoch=int(best['epoch'])
        row=hist[epoch-1]; assert row['epoch']==epoch
        th=float(row['selected_threshold']); assert 0<=th<=1
        write(MODEL_DIR/'threshold.json',dict(selected_threshold=th,best_epoch=epoch,selection_split='frontend_val',objective='F1'))
        write(MODEL_DIR/'training_summary.json',dict(epochs_run=len(hist),best_epoch=epoch,validation=row))
        mark('s4_test',epochs_run=len(hist),best_epoch=epoch,threshold=th)
        avg=test(th,epoch); assert inputs()==hashes
        mark('complete',epochs_run=len(hist),best_epoch=epoch,threshold=th,equal_lambda=avg)
        print('DLTS-greedy:',json.dumps(avg),flush=True)
    except BaseException as exc:
        mark('failed',error=str(exc)); raise


if __name__=='__main__': main()
