"""Finish ddpm-LC-256-ensemble-v3: sample its missing dates and merge them into ensemble_samples.pkl.

The original run drew number_of_samples = 60 dates. draw_dates takes them from random.Random(sample_seed),
so they are the first 60 of the 100 draws every other run is scored on. This samples the remaining draws
[n_done, 100) with the same weights and configs as the original (its config.txt: clamp_x0 = True,
lead_months = 1, shifted_cosine 256, 10 members, member seeds 0-9). It then appends them, so the merged
pickle equals one 100-date run. forecast() seeds each member per date (torch.manual_seed(member)),
so on the same device the new dates get the same initial noise they would have had in that run.

Resumable: the new draws go to ensemble_samples_from<start>.pkl, written after every date, and next
to the original pickle. If the job is killed, resubmit it. It counts the draws already in the
original pickle and in every part file and samples only the rest. Once all draws exist, it merges
them into ensemble_samples.pkl. The original is first renamed to ensemble_samples_first<n>.pkl and the
parts to *.merged, so nothing is deleted and a rerun does not count them twice.
"""
import os
import pickle
from pathlib import Path

import pandas as pd

from config import UnetConfig, DDPMConfig, TrainConfig, EnsembleConfig
from utils.helper_functions import snapshot_text
from utils.sampling import forecast, forecast_dataset, ddpm_forecaster, draw_dates

N_DATES = 100  # as every other run in plotting/final_results.py

ens_conf = EnsembleConfig()
ens_conf.method = "ddpm"
ens_conf.weights = "results/ddpm-corrected-land-256/final_weights.pth"
ens_conf.n_members = 10
ens_conf.experiment_name = "ddpm-LC-256-ensemble-v3"
ens_conf.mean_only = False

unet_conf = UnetConfig()  # unchanged since the original run

ddpm_conf = DDPMConfig()
ddpm_conf.timesteps = 1000
ddpm_conf.schedule = "shifted_cosine"
ddpm_conf.cosine_shift_res = 256
ddpm_conf.cosine_shift_res_t0 = None
ddpm_conf.clamp_x0 = True        # the original run clamped; config.py now defaults to False
ddpm_conf.sampler = "ddpm"
ddpm_conf.residual_context = False

train_conf = TrainConfig()
train_conf.lead_months = 1       # config.py now says 6, which would also change the date pool
train_conf.sample_seed = 0
train_conf.number_of_samples = N_DATES
train_conf.batch_size = 4

out_dir = Path(train_conf.samples_dir) / ens_conf.experiment_name
main_path = out_dir / "ensemble_samples.pkl"
member_seeds = list(range(ens_conf.n_members))

# Fail now, not hours in.
assert Path(ens_conf.weights).exists(), f"missing weights: {ens_conf.weights} (submit from the repo root)"
assert main_path.exists(), f"missing the original samples: {main_path}"


def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def part_paths():
    """The continuation pickles, in draw order (the start index is zero-padded in the name)."""
    return sorted(out_dir.glob("ensemble_samples_from*.pkl"))


def draws_in(path):
    """(draw index the file starts at, number of dates it holds)."""
    start = 0 if path == main_path else int(path.stem.removeprefix("ensemble_samples_from"))
    payload = load(path)
    n = len(payload[0])
    del payload
    return start, n


test_ds = forecast_dataset(train_conf)
draws = draw_dates(test_ds, N_DATES, train_conf.sample_seed)

# Count what is done, and check the pieces line up end to end.
pieces = [main_path] + part_paths()
n_done = 0
for path in pieces:
    start, n = draws_in(path)
    assert start == n_done, f"{path.name} starts at draw {start}, but the draws before it end at {n_done}"
    if path == main_path:
        n_first = n
    n_done += n
    print(f"{path.name}: draws {start}-{start + n - 1}")
assert n_done <= N_DATES, f"{n_done} draws already exist, more than N_DATES = {N_DATES}"
if n_done == N_DATES and len(pieces) == 1:
    raise SystemExit(f"{main_path} already holds all {N_DATES} draws -- nothing to do.")

if n_done < N_DATES:
    print(f"\n===== {ens_conf.experiment_name}: sampling draws {n_done}-{N_DATES - 1} "
          f"({N_DATES - n_done} dates x {ens_conf.n_members} members), clamp_x0={ddpm_conf.clamp_x0} =====")
    # Next to config.txt, so the original snapshot stays as it was.
    (out_dir / f"config_from{n_done:03d}.txt").write_text(
        snapshot_text((ens_conf, unet_conf, ddpm_conf, train_conf)))
    forecaster = ddpm_forecaster(ens_conf.weights, test_ds, train_conf, unet_conf, ddpm_conf)
    part_path = out_dir / f"ensemble_samples_from{n_done:03d}.pkl"
    forecast(forecaster, test_ds, member_seeds, N_DATES, train_conf.sample_seed, part_path,
             mean_only=ens_conf.mean_only, start=n_done)
    pieces.append(part_path)

# Merge, in draw order.
print("\nMerging " + ", ".join(p.name for p in pieces))
samples, contexts, targets, times, losses = [], [], [], [], []
for path in pieces:
    s, c, t, d, seeds, l = load(path)
    assert list(seeds) == member_seeds, f"{path.name} has member seeds {seeds}, expected {member_seeds}"
    samples += s
    contexts += c
    targets += t
    times += d
    losses += list(l) if l is not None else [None] * len(s)
    del s, c, t, d, l

# Every date must be the one the same-seed 100-draw run would have forecast at that position.
assert len(times) == N_DATES, f"merged {len(times)} dates, expected {N_DATES}"
for i, (idx, d) in enumerate(zip(draws, times)):
    expected = test_ds.get_dates(idx)
    assert pd.Timestamp(d[0]) == pd.Timestamp(expected[0]), \
        f"draw {i}: pickle has target {d[0]}, draw_dates gives {expected[0]}"
if any(l is None for l in losses):  # a piece without sampling losses: drop them all, as load_leads expects
    print("Some piece has no sampling losses -- the merged pickle stores none.")
    losses = None

tmp_path = out_dir / "ensemble_samples.pkl.tmp"
with open(tmp_path, "wb") as f:
    pickle.dump((samples, contexts, targets, times, member_seeds, losses), f)

# Keep the pieces under names the counting above does not pick up again.
os.replace(main_path, out_dir / f"ensemble_samples_first{n_first:03d}.pkl")
for path in pieces[1:]:
    os.replace(path, path.with_suffix(".pkl.merged"))
os.replace(tmp_path, main_path)
print(f"Wrote {len(samples)} dates ({len(set(pd.Timestamp(d[0]) for d in times))} distinct) "
      f"x {ens_conf.n_members} members to {main_path}")
