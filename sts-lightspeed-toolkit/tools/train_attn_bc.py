"""DeckAttention-only weighted BC on card-reward/RETAIN select screens.

    python tools/train_attn_bc.py --weights runs/v2_reward2_a20_20m/weights.pt \
        --select runs/card_select_teacher_full_v21 --epochs 1 --max-batches 9 \
        --batch 256 --target-weight 6 --skip-weight 4 --other-card-weight 0.35 \
        --out-prefix runs/v21_attn_w6_R_

Freezes every parameter except DeckAttention, so the shared encoder/trunk and
other policy heads stay at the baseline checkpoint.
"""
import argparse, copy, json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "examples" / "silent_a20"))
sys.path.insert(0, str(ROOT / "bindings"))
from agent import EmbedAgent, ACT_CHOICE, token_keep
ap=argparse.ArgumentParser()
ap.add_argument("--weights", default=str(ROOT / "runs" / "v2_reward2_a20_20m" / "weights.pt"))
ap.add_argument("--select", default=str(ROOT / "runs" / "card_select_teacher_full_v21"))
ap.add_argument("--out-prefix", default=str(ROOT / "runs" / "v21_attn_bc_e"))
ap.add_argument("--epochs", type=int, default=4)
ap.add_argument("--max-batches", type=int, default=0)
ap.add_argument("--batch", type=int, default=256)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--skip-weight", type=float, default=4.0)
ap.add_argument("--medium-weight", type=float, default=3.0)
ap.add_argument("--low-weight", type=float, default=1.5)
ap.add_argument("--other-card-weight", type=float, default=1.0)
ap.add_argument("--soft-labels", action="store_true",
                help="train toward the teacher distribution probs over slots (soft CE) instead of the one-hot best")
ap.add_argument("--compact", action="store_true")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a=ap.parse_args()
MEDIUM_NAMES=["Tactician","Acrobatics","Footwork"]
LOW_NAMES=["Well-Laid Plans","Terror","Noxious Fumes","Backflip","Catalyst","Wraith Form"]
def canon(s): return "".join(ch for ch in str(s or "").lower() if ch.isalnum())
MEDIUM={canon(x) for x in MEDIUM_NAMES}
LOW={canon(x) for x in LOW_NAMES}
dev=torch.device(a.device)
ck=torch.load(a.weights,map_location="cpu",weights_only=True)
agent=EmbedAgent(**ck["model"]).to(dev); agent.load_state_dict(ck["agent"]); agent.eval()
for n,p in agent.named_parameters(): p.requires_grad_(n.startswith("attn."))
params=[p for p in agent.parameters() if p.requires_grad]
print("attn params", sum(p.numel() for p in params), flush=True)
z=np.load(Path(a.select)/"select_states.npz"); obs=z["obs"]; mask=z["mask"].astype(bool)
labels=[json.loads(l) for l in open(Path(a.select)/"labels.jsonl",encoding="utf-8")]
keep=[]; ys=[]; sw=[]; soft=[]; counts={"medium":0,"low":0,"skip":0,"other":0,"retain":0}
for i,r in enumerate(labels):
    best=r.get("best") or []
    if r.get("task") in ("discard","retain","card") and len(best)==1:
        keep.append(i); y=best[0]; ys.append(y)
        if r.get("task")=="card":
            cslots=list(r.get("card_slots") or []); cards=list(r.get("cards") or [])
            if y not in cslots:
                sw.append(a.skip_weight); counts["skip"]+=1
            else:
                k=cslots.index(y); card=canon(cards[k]) if k<len(cards) else ""
                if card in MEDIUM:
                    sw.append(a.medium_weight); counts["medium"]+=1
                elif card in LOW:
                    sw.append(a.low_weight); counts["low"]+=1
                else:
                    sw.append(a.other_card_weight); counts["other"]+=1
        else:
            sw.append(1.0); counts["retain"]+=1
        if a.soft_labels:
            slots=list(r.get("slots") or [])
            probs=list(r.get("probs") or [])
            if slots and len(slots)==len(probs) and abs(sum(probs)-1.0) < 1e-3:
                soft.append((slots, probs))
            else:
                soft.append(([y], [1.0]))
obs=obs[keep]; mask=mask[keep]; ys=np.asarray(ys,dtype=np.int64); sw=np.asarray(sw,dtype=np.float32)
print("samples", len(ys), "medium", sorted(MEDIUM_NAMES), "low", sorted(LOW_NAMES), counts,
      "mean_w", float(sw.mean()), flush=True)
opt=torch.optim.Adam(params,lr=a.lr); rng=np.random.default_rng(0); seen=0
for ep in range(1,a.epochs+1):
    order=rng.permutation(len(ys)); tot=0.0; nb=0
    for s in range(0,len(ys),a.batch):
        if a.max_batches and seen >= a.max_batches: break
        ii=order[s:s+a.batch]; o_np=obs[ii]
        o=torch.as_tensor(o_np,device=dev); m=torch.as_tensor(mask[ii],dtype=torch.bool,device=dev)
        dist,_=agent.dist_value(o,m,keep=token_keep(o_np) if a.compact else None)
        if a.soft_labels:
            logp=torch.log_softmax(dist.logits.float(),-1)
            losses=[]
            for local, j in enumerate(ii.tolist()):
                slots,probs=soft[j]
                acts=torch.as_tensor([ACT_CHOICE+int(x) for x in slots],device=dev)
                p=torch.as_tensor(probs,dtype=logp.dtype,device=dev)
                losses.append(-(p*logp[local].index_select(0,acts)).sum())
            loss=(torch.stack(losses)*torch.as_tensor(sw[ii],device=dev)).mean()
        else:
            loss=F.cross_entropy(dist.logits, torch.as_tensor(ACT_CHOICE+ys[ii],device=dev), reduction="none")
            loss=(loss*torch.as_tensor(sw[ii],device=dev)).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); seen+=1; tot+=float(loss.detach()); nb+=1
        if a.max_batches and seen >= a.max_batches: break
    ck2=dict(ck); ck2["agent"]=copy.deepcopy(agent.state_dict())
    outp=f"{a.out_prefix}{ep}.pt"; torch.save(ck2,outp)
    print("epoch",ep,"batches",nb,"seen",seen,"loss",tot/max(1,nb),"saved",outp,flush=True)
    if a.max_batches and seen >= a.max_batches: break
