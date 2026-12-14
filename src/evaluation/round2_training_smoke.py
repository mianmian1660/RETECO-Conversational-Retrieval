"""Real one-step backward sanity check without gold or saved experimental models."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
from common.base import dump,require_gpu
from common.round2 import root,keep,serialize
from methods.round2_learning import qlora,log_probability,selector_model


def main():
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['generator','selector']); a=p.parse_args()
    require_gpu(root(),'training-smoke-'+a.stage)
    row={'query':'How can a robot measure distance?','history':'The robot uses a lidar sensor.'}
    if a.stage=='generator':
        torch,tok,model=qlora()
        parameters=[p for p in model.parameters() if p.requires_grad]
        model.train()
        loss=-log_probability(torch,tok,model,row,serialize(keep()))
    else:
        torch,tok,model=selector_model()
        parameters=list(model.parameters())
        model.train()
        better={'completion':serialize({'action':'rewrite','query':'How can lidar measure distance?','anchors':['lidar sensor']})}
        worse={'completion':serialize(keep())}
        loss=torch.nn.functional.softplus(-(model(row,better)-model(row,worse)))
    before=[p.detach().clone() for p in parameters]
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and bool(p.grad.abs().sum()>0) for p in parameters)
    optimizer=torch.optim.AdamW(parameters,lr=1e-5); optimizer.step()
    changed=sum(bool((p.detach()!=q).any()) for p,q in zip(parameters,before))
    assert changed>0
    record={'complete':True,'loss':float(loss.detach()),'updated_tensors':changed,
            'peak_allocated':torch.cuda.max_memory_allocated(),'input':'synthetic q/H; no gold'}
    dump(root()/'manifests'/('training-smoke-'+a.stage+'.json'),record)
    print(record,flush=True)


if __name__=='__main__': main()
