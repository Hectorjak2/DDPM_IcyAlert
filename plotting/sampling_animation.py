"""Frames of one DDPM reverse chain, for an animation of how a forecast is generated.

Loads ddpm-corrected-land-256 (shifted cosine, cosine_shift_res=256), forecasts k+1 for one test
date and saves the current state k + residual_std * x_t, as SIC, every FRAME_EVERY reverse steps:
1000 steps / 10 = 100 frames, from t = 990 (almost pure noise) down to t = 0 (the final sample).

The loop is ConditionalDDPM.sample with a snapshot added; each step is the model's own p_sample.

Writes to OUT_DIR:
    frame_000.png ... frame_099.png   one per snapshot, in chain order
    frames.npz                        the raw fields (SIC, land NaN), their t, the target k+1 and
                                      the context (k, k-1), to restyle frames without resampling
Make the animation with e.g.
    ffmpeg -framerate 12 -i results/ddpm-corrected-land-256/chain_frames/frame_%03d.png -pix_fmt yuv420p chain.mp4

Run from the repo root: python -m plotting.sampling_animation
"""
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from config import DDPMConfig, TrainConfig, UnetConfig
from plotting.evaluation import SIC_CMAP
from utils.dataloader import to_data_range, to_model_range
from utils.sampling import ddpm_forecaster, draw_dates, forecast_dataset

RUN = "ddpm-corrected-land-256"
# The run sampled straight after training, so its samples.pkl came from the final weights, not the best.
WEIGHTS = f"results/{RUN}/final_weights.pth"
OUT_DIR = Path(f"results/{RUN}/chain_frames")
FRAME_EVERY = 10
DATE_INDEX = 0  # which test date, in draw_dates order (sample_seed 0): 0 = the first date in the run's samples.pkl
SEED = 0  # initial and per-step noise; forecast() seeds member 0 the same way

# The run's settings, from results/RUN/config.txt. config.py has moved on since (clamp_x0, lead_months),
# so they are pinned here rather than read from the defaults.
ddpm_cfg = replace(DDPMConfig(), timesteps=1000, schedule="shifted_cosine", cosine_shift_res=256,
                   cosine_shift_res_t0=None, clamp_x0=True, sampler="ddpm", residual_context=False)
unet_cfg = replace(UnetConfig(), out_channels=1, dropout=0.1, groups=8, time_emb_dim=64,
                   channels=[64, 128, 128, 128], n_res_blocks=1, attention=True)
train_cfg = replace(TrainConfig(), lead_months=1, sample_seed=0)

test_ds = forecast_dataset(train_cfg)
forecaster = ddpm_forecaster(WEIGHTS, test_ds, train_cfg, unet_cfg, ddpm_cfg)
ddpm, model = forecaster.ddpm, forecaster.model
assert ddpm.timesteps % FRAME_EVERY == 0

idx = draw_dates(test_ds, DATE_INDEX + 1, train_cfg.sample_seed)[DATE_INDEX]
context, target = test_ds.get_rollout(idx)  # (k, k-1), (k+1,)
context, target = test_ds.to_sic(context), test_ds.to_sic(target)
month = test_ds.get_month(idx)
target_date, k_date, km1_date = (str(d)[:10] for d in test_ds.get_dates(idx))
print(f"Forecasting {target_date} from k = {k_date}, k-1 = {km1_date}")

# As in ConditionalDDPM.sample: land NaN -> 0 in the context, day k is the base the residual is added to
ctx = torch.nan_to_num(to_model_range(context), nan=0.0).unsqueeze(0)  # [1, 2, H, W]
base = ctx[:, 0:1]
cond = ddpm.build_context(ctx)
month_t = torch.tensor([month], device=ddpm.device).long()


def to_sic(xt: torch.Tensor) -> np.ndarray:
    """Chain state -> SIC [H, W], land NaN; the reconstruction sample() returns at the end."""
    rec = to_data_range((base + ddpm.residual_std * xt).clamp(-1.0, 1.0))
    return rec.masked_fill(~ddpm.water_mask, float("nan"))[0, 0].cpu().numpy()


torch.manual_seed(SEED)
height, width = ddpm.water_mask.shape[-2:]
xt = torch.randn((1, 1, height, width), device=ddpm.device)
frames, frame_t = [], []
with torch.no_grad():
    for t in tqdm(reversed(range(ddpm.timesteps)), total=ddpm.timesteps, desc="reverse chain"):
        xt = ddpm.p_sample(model, torch.cat([xt, cond], dim=1), torch.tensor([t], device=ddpm.device).long(),
                           month_t, base)
        # p_sample at index t returns x_t in 0-indexed time, so the call at t = 0 gives the final sample
        if t % FRAME_EVERY == 0:
            frames.append(to_sic(xt))
            frame_t.append(t)

OUT_DIR.mkdir(parents=True, exist_ok=True)
np.savez_compressed(OUT_DIR / "frames.npz", frames=np.stack(frames), t=np.array(frame_t),
                    target=target[0].cpu().numpy(), context=context.cpu().numpy(),
                    dates=np.array([target_date, k_date, km1_date]))

# Plain PNGs for video: no LaTeX (plotting.config turns it on), fixed size so every frame lines up
plt.rcParams.update({"text.usetex": False, "axes.grid": False})
for i, (field, t) in enumerate(zip(tqdm(frames, desc="frames"), frame_t)):
    fig, ax = plt.subplots(figsize=(5, 5.4))
    im = ax.imshow(field, cmap=SIC_CMAP, vmin=0.0, vmax=1.0, origin="lower", interpolation="none")
    ax.set_axis_off()
    ax.set_title(f"Forecast of {target_date}   reverse step t = {t:>3d}")
    fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.04, pad=0.03, label="Sea-ice concentration")
    fig.savefig(OUT_DIR / f"frame_{i:03d}.png", dpi=200)
    plt.close(fig)

print(f"Wrote {len(frames)} frames to {OUT_DIR}")
