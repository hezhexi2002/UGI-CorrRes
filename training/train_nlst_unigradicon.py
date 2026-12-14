"""Continue the public uniGradICON model on the released NLST training pairs."""

import argparse
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import nibabel as nib
from torch.utils.data import Dataset, DataLoader
import unigradicon


def window_ct(v, lo=-1000., hi=1000.):
    v = np.asarray(v, dtype=np.float32)
    out = (np.clip(v, lo, hi) - lo) / (hi - lo)
    out[~np.isfinite(v)] = 0.0
    return out


class LungPairDataset(Dataset):
    def __init__(self, train_root, device=torch.device("cpu"), desired_shape=(175, 175, 175)):
        self.train_root = Path(train_root).expanduser()
        self.ids = sorted(p.name.split("_")[1] for p in self.train_root.glob("NLST_*_INSP.nii.gz"))
        self.device = device
        self.desired_shape = desired_shape

    def __len__(self):
        return len(self.ids)

    def _load_resized(self, path):
        v = nib.load(str(path)).get_fdata().astype(np.float32)
        # Match itk_wrapper.register_pair: np.array(ITK image) is [Z,Y,X].
        v = v.transpose(2, 1, 0)
        v = window_ct(v, -1000., 1000.)
        t = torch.from_numpy(v.copy()).unsqueeze(0).unsqueeze(0).float()  # [1,1,Z,Y,X]
        if t.shape[2:] != self.desired_shape:
            t = F.interpolate(t, size=self.desired_shape, mode="trilinear", align_corners=False)
        return t.squeeze(0)  # [1,Z,Y,X]; DataLoader adds the batch dimension

    def __getitem__(self, idx):
        sid = self.ids[idx]
        insp = self._load_resized(self.train_root / f"NLST_{sid}_INSP.nii.gz")
        exp = self._load_resized(self.train_root / f"NLST_{sid}_EXP.nii.gz")
        return exp, insp  # moving=EXP, fixed=INSP


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-root", required=True)
    ap.add_argument("--out-weights", default="runs/nlst/final.trch")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--desired-shape", nargs=3, type=int, default=[175, 175, 175])
    ap.add_argument("--logfile", default="runs/nlst/training.log")
    ap.add_argument("--checkpoint-dir", default=None)
    ap.add_argument("--checkpoint-every-steps", type=int, default=50,
                    help="Save every N updates (0 for epoch checkpoints only)")
    ap.add_argument("--seed", type=int, default=2026)
    return ap.parse_args()


def main():
    args = parse_args()
    out_weights = Path(args.out_weights).expanduser()
    out_weights.parent.mkdir(parents=True, exist_ok=True)
    Path(args.logfile).expanduser().parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.checkpoint_dir).expanduser() if args.checkpoint_dir else out_weights.parent / f"{out_weights.stem}_checkpoints"
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        print("WARNING: CUDA not available, training on CPU will be very slow", flush=True)

    ds = LungPairDataset(args.train_root, device=device, desired_shape=tuple(args.desired_shape))
    if len(ds) != 200 or len(set(ds.ids)) != 200:
        raise ValueError(f"Expected 200 distinct training subjects, got {len(ds)}")
    for sid in ds.ids:
        for phase in ("INSP", "EXP"):
            path = ds.train_root / f"NLST_{sid}_{phase}.nii.gz"
            if not path.is_file():
                raise FileNotFoundError(path)
    ckpt_dir.mkdir(parents=True, exist_ok=False)
    print(f"Dataset size: {len(ds)}", flush=True)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    net = unigradicon.get_unigradicon().to(device)
    net.train()
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)

    generator = torch.Generator().manual_seed(args.seed)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=2,
                    drop_last=True, generator=generator)

    log = open(Path(args.logfile).expanduser(), "w")
    def logprint(s):
        print(s, flush=True)
        log.write(s + "\n")
        log.flush()

    logprint(f"device={device} desired_shape={tuple(args.desired_shape)} lr={args.lr} epochs={args.epochs} batch_size={args.batch_size}")
    logprint(f"input_order=ZYX seed={args.seed} checkpoint_every_steps={args.checkpoint_every_steps}")
    logprint(f"checkpoint_dir={ckpt_dir}")
    t0 = time.time()
    global_step = 0
    for epoch in range(args.epochs):
        ep_loss = 0.0
        nb = 0
        for i, (moving, fixed) in enumerate(dl):
            moving = moving.to(device); fixed = fixed.to(device)
            optimizer.zero_grad()
            loss_obj = net(moving, fixed)
            loss = loss_obj.all_loss
            loss.backward()
            optimizer.step()
            global_step += 1
            ep_loss += float(loss.detach())
            nb += 1
            if i % 10 == 0:
                logprint(f"epoch {epoch} iter {i}/{len(dl)} loss={float(loss.detach()):.4f} ic={float(loss_obj.inverse_consistency_loss.detach()):.4f}")
            if args.checkpoint_every_steps > 0 and global_step % args.checkpoint_every_steps == 0:
                step_path = ckpt_dir / f"step_{global_step:06d}.trch"
                torch.save(net.state_dict(), str(step_path))
                logprint(f"saved checkpoint to {step_path}")
        logprint(f"== epoch {epoch} done mean_loss={ep_loss/nb:.4f} elapsed={time.time()-t0:.1f}s ==")
        ckpt_path = ckpt_dir / f"epoch_{epoch + 1:03d}.trch"
        torch.save(net.state_dict(), str(ckpt_path))
        logprint(f"saved checkpoint to {ckpt_path}")

    torch.save(net.state_dict(), str(out_weights))
    logprint(f"saved weights to {out_weights}")
    log.close()


if __name__ == "__main__":
    main()
