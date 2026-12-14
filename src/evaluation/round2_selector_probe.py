"""Minimal DeBERTa checkpoint backward probe; no dataset or training checkpoint writes."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
from common.round2 import root,serialize,keep
from common.base import require_gpu,dump
from methods.round2_learning import selector_model


def main():
    p=argparse.ArgumentParser(); p.add_argument('--mode',choices=['original','nonreentrant','none'],required=True)
    p.add_argument('--single',action='store_true'); a=p.parse_args()
    require_gpu(root(),'selector-checkpoint-probe')
    torch,tok,model=selector_model()
    if a.mode=='original': model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':True})
    if a.mode=='nonreentrant': model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    if a.mode=='none': model.encoder.gradient_checkpointing_disable()
    model.train()
    row={'query':'How can a robot measure distance?','history':'The robot uses a lidar sensor.'}
    better={'completion':serialize({'action':'rewrite','query':'How can lidar measure distance?','anchors':['lidar sensor']})}
    score=model(row,better)
    loss=score if a.single else torch.nn.functional.softplus(-(score-model(row,{'completion':serialize(keep())})))
    loss.backward()
    assert any(p.grad is not None and bool(p.grad.abs().sum()>0) for p in model.parameters())
    result={'mode':a.mode,'single':a.single,'passed':True,'peak_allocated':torch.cuda.max_memory_allocated()}
    dump(root()/'manifests'/f'selector-probe-{a.mode}-{a.single}.json',result)
    print(result,flush=True)


if __name__=='__main__': main()
