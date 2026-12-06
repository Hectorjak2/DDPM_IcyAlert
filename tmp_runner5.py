"""Context-reliance analysis: how much each model uses its conditioning (k, k-1).

For each run, analysis_sampling (utils/sampling.py) draws N_DATES test dates and samples each one
three times:
- true context:  (k, k-1) of the date itself.
- shuffled:      (k, k-1) of another test date at least 30 days away. The residual is still added
                 to the true day k, so this measures reliance on the context, not a wrong baseline.
- nulled:        all-zero context (model range, i.e. SIC 0.5, the value land is filled with in
                 training), also added to the true k.
Each date's three chains share their noise (seeded per date), and the dates, the shuffled
contexts and the noise are the same for all three runs (same sample_seed). So per date and
reverse step, MSE(shuffled) - MSE(true) and MSE(nulled) - MSE(true) are paired differences that
compare directly across the runs. A model that ignores its context shows ~0 difference.

Sampling only: same weights and DDPM settings as the original runs (their config.txt). unfolded_loss
and dose_loss affect only the training loss, so they are off here. The truncated-t sweep is off
(TrainConfig.analysis_varying_t), since it would cost ~5.5 extra chains per date.

Writes {samples_dir}/ctx-<name>/loss_stats.pkl, read by `python -m plotting.sample_analysis`.
"""
from pathlib import Path

from config import UnetConfig, DDPMConfig, TrainConfig
from main import run_ddpm

N_DATES = 20

# (new experiment name, original run whose final weights are loaded)
RUNS = [
    ("ctx-256", "ddpm-corrected-land-256"),
    ("ctx-UNFOLD-v2", "ddpm-corrected-land-256-UNFOLD-v2"),
    ("ctx-DOSE", "ddpm-LC-256-DOSE"),
]

# Fail now, not hours in, if any run's weights are missing (paths relative to the submit dir).
missing = [p for p in (Path(TrainConfig().output_dir) / run / "final_weights.pth" for _, run in RUNS)
           if not p.exists()]
assert not missing, f"missing weights: {[str(p) for p in missing]}"

for name, run in RUNS:
    # Fresh configs each run, so nothing set for one run leaks into the next.
    unet_conf = UnetConfig()
    train_conf = TrainConfig()
    ddpm_conf = DDPMConfig()

    # As all three original runs (their config.txt).
    ddpm_conf.timesteps = 1000
    ddpm_conf.schedule = "shifted_cosine"
    ddpm_conf.cosine_shift_res = 256
    ddpm_conf.cosine_shift_res_t0 = None
    ddpm_conf.clamp_x0 = True           # config.py now defaults to False
    ddpm_conf.sampler = "ddpm"
    ddpm_conf.residual_context = False

    train_conf.experiment_name = name
    train_conf.training = False
    train_conf.sampling = True
    train_conf.analysis_sampling = True
    train_conf.analysis_varying_t = False
    train_conf.unfolded_loss = False    # training loss only
    train_conf.dose_loss = None         # training loss only
    train_conf.input_perturbation = None
    train_conf.validation_slice = None  # not training, so skip loading the validation block
    train_conf.number_of_samples = N_DATES
    train_conf.sample_seed = 0          # same dates, shuffled contexts and noise for every run
    train_conf.lead_months = 1
    # Relative to train_conf.output_dir (run_ddpm prepends it). Final weights, as the forecasts
    # in each run's samples.pkl were drawn right after training.
    train_conf.weights = f"{run}/final_weights.pth"

    print(f"\n===== {name}: weights {train_conf.weights}, {N_DATES} dates x (true, shuffled, nulled) context =====")

    run_ddpm(
        dataset=train_conf.dataset,
        forecast_period=train_conf.forecasting_slice,
        timesteps=ddpm_conf.timesteps,
        batch_size=train_conf.batch_size,
        epochs=train_conf.epochs,
        lr=train_conf.lr,
        experiment_name=train_conf.experiment_name,
        sampling=train_conf.sampling,
        train=train_conf.training,
        load_weights=train_conf.weights,
        ddpm_config=ddpm_conf,
        train_config=train_conf,
        unet_config=unet_conf,
    )
