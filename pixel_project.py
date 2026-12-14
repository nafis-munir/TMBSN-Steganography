"""Grayscale contextual prediction using the official TMBSN class."""
import argparse, json, random, sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch


def images(path):
    paths = sorted(Path(path).rglob('*.pgm'))
    if not paths: raise ValueError(f'No PGM images in {path}')
    if len({p.stem for p in paths}) != len(paths): raise ValueError('Duplicate image stems')
    return paths


def read(p):
    with Image.open(p) as im:
        a = np.array(im)
    if a.dtype != np.uint8 or a.ndim != 2: raise ValueError(f'Expected 8-bit grayscale: {p}')
    return a


def split(paths, folds, seed):
    if not 2 <= folds <= len(paths): raise ValueError('Invalid number of folds')
    order = np.random.default_rng(seed).permutation(len(paths))
    return [[paths[i] for i in part] for part in np.array_split(order, folds)]


def model(args):
    sys.path.insert(0, str(Path(args.repo).resolve()))
    from model.TMBSN import TMBSN
    return TMBSN(in_channels=1, feat_channels=args.features, block_nums=args.blocks).to(args.device)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def batch(paths, args):
    patches = []
    for _ in range(args.batch):
        a = read(random.choice(paths)); h,w = a.shape; n=args.patch
        if min(h,w)<n: raise ValueError('Patch too large')
        i=random.randrange(h-n+1); j=random.randrange(w-n+1)
        p=a[i:i+n,j:j+n]
        p=np.rot90(p,random.randrange(4))
        if random.random()<.5: p=np.fliplr(p)
        patches.append(p.copy())
    return torch.from_numpy(np.stack(patches)).to(args.device,dtype=torch.float32).unsqueeze(1)/255.


def train(paths, args, fold):
    seed_all(args.seed+fold)
    net=model(args); opt=torch.optim.Adam(net.parameters(),lr=args.lr)
    # Fixed training budget; no held-out image used to select checkpoint.
    net.train()
    for step in range(1,args.steps+1):
        x=batch(paths,args); opt.zero_grad(set_to_none=True)
        y=net(x,args.hole)
        # Exclude a small patch border to reduce artificial zero-padding effects.
        m=args.margin
        loss=(y[:,:,m:-m,m:-m]-x[:,:,m:-m,m:-m]).square().mean() if m else (y-x).square().mean()
        if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss')
        loss.backward(); opt.step()
        if step==1 or step%100==0 or step==args.steps: print(f'fold {fold} step {step}/{args.steps} MSE={loss.item():.6f}',flush=True)
    path=Path(args.out)/'checkpoints'/f'fold_{fold}.pt'; path.parent.mkdir(parents=True,exist_ok=True)
    torch.save({'model':net.state_dict(),'features':args.features,'blocks':args.blocks,'hole':args.hole,'train_names':[p.name for p in paths]},path)
    return net


def verify_blind(net,args):
    # Numerical spot check: perturb center and compare output at center.
    net.eval(); n=max(32,args.patch); c=n//2
    with torch.no_grad():
        x=torch.rand(1,1,n,n,device=args.device); y=x.clone(); y[:,:,c,c]=1-x[:,:,c,c]
        d=(net(x,args.hole)[:,:,c,c]-net(y,args.hole)[:,:,c,c]).abs().max().item()
    if d>1e-6: raise RuntimeError(f'Blind-spot check failed: {d}')
    print(f'Blind-spot spot check: {d:.3g}',flush=True)


def main():
    p = argparse.ArgumentParser(description="Train TM-BSN for grayscale pixel prediction")
    p.add_argument('--covers', required=True, help='Directory of 8-bit grayscale PGM images')
    p.add_argument('--repo', default='TM-BSN')
    p.add_argument('--out', default='output')
    p.add_argument('--folds', type=int, default=5)
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--patch', type=int, default=128)
    p.add_argument('--margin', type=int, default=8)
    p.add_argument('--features', type=int, default=48)
    p.add_argument('--blocks', type=int, default=5)
    p.add_argument('--hole', type=int, default=1)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--limit', type=int, default=0, help='Limit images for a smoke test')
    args = p.parse_args()
    if min(args.steps, args.batch, args.patch, args.features, args.blocks, args.hole) <= 0 or args.margin < 0 or 2*args.margin >= args.patch or args.limit < 0:
        p.error('Invalid training parameters')
    paths = images(args.covers)
    if args.limit:
        paths = paths[:args.limit]
    parts = split(paths, args.folds, args.seed)
    jobs = [([q for j, part in enumerate(parts) if j != i for q in part], part) for i, part in enumerate(parts)]
    root = Path(args.out)
    root.mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in vars(args).items() if k not in ('covers', 'repo', 'out')}
    (root/'config.json').write_text(json.dumps(config, indent=2))
    (root/'splits.json').write_text(json.dumps([{'fold': i, 'train': [q.name for q in tr], 'held_out': [q.name for q in te]} for i, (tr, te) in enumerate(jobs)], indent=2))
    for fold, (tr, te) in enumerate(jobs):
        net = train(tr, args, fold)
        verify_blind(net, args)
        del net
    print(f'Trained {len(jobs)} models; checkpoints in {root / "checkpoints"}')


if __name__ == '__main__':
    main()
