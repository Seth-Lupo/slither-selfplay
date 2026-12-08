# Notes for coding agents

Read README.md first (layout, weights table, how to launch). Things that aren't obvious from the code:

- **The observation is the contract.** `sp/sim.py` (`World.observe`) and `live/obs.py` (`build`, `scalars`) must produce the
  same 9x64x64 + 14 tensor for the same situation. Change one, change both, and a checkpoint trained before the change
  won't work after it. `NCH, NSC, NA, OBS` in sim.py set the Net's shapes.
- **Versions.** v4 view = current `sp/sim.py` + `live/obs.py`. Checkpoints in `1_selfplay_pretrained/v3_old_view/` and `2_live_finetuned/live4_*` use the old v3
  view (`sp/sim_v3.py`, `live/obs_v3view.py`). They load into the same Net, but they'll play badly with the v4 view and won't error.
  `v1_old_net/`, `v2_old_net/` and `live1_*` have different shapes (`sp/train_v2_aggr.py` Net).
- **Action convention.** Positive turn = increasing angle in raw screen coords (y down). `obs.turn_of` maps action -> turn; the
  sim models the control lag and turn gain, so there's no compensation on the live side.
- **Which checkpoint is what:** `manifest.json` in the HF repo (parent, view, code, description for every file).
- **Checkpoint formats.** sp: `ckpt.pt` = {net, opt, upd, decisions, elapsed, pool, args}, `policy.pt` = raw state_dict.
  live: `policy.pt` = {ver, sd}, `learner.pt` = {ver, sd, opt}.
- **Runtime layout on the node** (launch scripts hardcode it; `scripts/deploy_node.sh` builds it): `/tmp/slither/{sp4,live5,harness,rl,mg/venv}`.
  Runs stop by touching `$ROOT/STOP` (the `stop.sh` scripts); launch loops restart crashed processes.
- **Cheap tests before using the cluster.** The sim runs on one GPU (or CPU, slowly) with small `--arenas/--snakes`.
  `harness/scripts/smoke.py` checks one real game (turn sign, boost, death). `live/watch.py` runs one live game locally with the
  policy panel.
- **Metrics.** Self-play: `stats.jsonl` (surv_p, peak_p, kills_p, entropy, kl, explained_var). Live: `episodes.jsonl` per game
  (seconds, best, kills, greedy, prof, ver); compare medians over greedy games with the same profile.
- Never commit proxies, tokens, or weights (.gitignore covers them).
