# slither-selfplay

A slither.io agent built in two stages:

1. **Self-play.** PPO trains on a slither.io-like simulator written in PyTorch that runs entirely on the GPU. The physics constants were measured from the live game. One 8×H200 node runs about 960k snakes in 9,600 arenas at about 400k decisions/s.
2. **Real-server fine-tuning.** The self-play policy keeps training with PPO while it plays real slither.io. That means 180 headless-Chromium games at once, sent through residential proxies, with live dashboards.

Every intermediate checkpoint is on Hugging Face: **https://huggingface.co/mundoamundo/slither-selfplay**

You can start from any of three points:

| start from | what you get | entry point |
|---|---|---|
| **raw** | a fresh network, trained by self-play from scratch | `SP_INIT= bash sp/launch.sh` |
| **self-play pretrained** | `recommended/selfplay_pretrained.pt`: simulator only, never played a real server. Use it to continue self-play or as the starting point for live fine-tuning | `sp/launch.sh` (resume) / `LIVE_INIT=... live/launch.sh` |
| **live fine-tuned (full pipeline)** | `recommended/live_finetuned.pt`: the policy above after PPO on real servers | `live/watch.py` (watch one game on your laptop), or as `LIVE_INIT` to keep training |

Other related repos:
- [`Seth-Lupo/slither-bot`](https://github.com/Seth-Lupo/slither-bot) is a minimal "just watch it play" repo that ships `live4_v388`.
- [`Seth-Lupo/slither-agent`](https://github.com/Seth-Lupo/slither-agent) is the full research history, including the video world-model (WAM) and the earlier RL.

---

## Layout

```
sp/        self-play: sim.py (batched GPU world, the observation), train.py (8-GPU PPO + league), dash/ (dashboard page)
           sim_v3.py/train_v3.py and sim_v2_aggr.py/train_v2_aggr.py = the exact code behind the v3 and v2 checkpoints
live/      real servers: obs.py (browser state -> the sim's observation, "v4 view"), live.py (actors), learn.py (PPO learner),
           watch.py (one visible game on your laptop), dash/ (dashboard page); brain/hub/sync/launch_cpu = parked CPU-node scaling
harness/   slither.io as an environment: Playwright/Chromium per game, page.js (in-page reader + steering), proxies
web/       web.sh: serves both dashboards on the node (port 8773), optional Cloudflare tunnel
scripts/   deploy_node.sh (set up a GPU node), get_weights.sh (download checkpoints)
```

## How it works

- **Observation.** The snake sees a 64×64 egocentric grid, rotated so its heading points up, that zooms out as it grows. It has 9 channels: other bodies, other heads, head velocity forward and right, food, the map edge, its own body, other bodies' size, and *remains* (food dropped where a snake died). It also gets 14 scalars: speed, boost, length, edge distance and bearing, its last two actions, and a **4-number reward profile**. For full details, see the docstrings in `sp/sim.py` and `live/obs.py`.
- **Actions.** It decides every 0.1 s, choosing from 64 actions (32 turn amounts × boost on/off).
- **Network.** An IMPALA ResNet (32/64/64 channels) plus the scalars feeds a 512-unit layer, which outputs the policy and the value (`Net` in `sp/train.py`). The weights file is about 10 MB.
- **Reward profiles.** The reward is graze·Δlog length + remains·(eaten remains) + kill·kills − death. Each snake draws a random profile, and that profile is part of its input. One network learns every play style, and you pick the style when you run it. Named profiles are listed in `live/obs.py` `SWEEP`, and `watch.py --w` sets a custom one.
- **League.** 75% of slots are the current policy and the rest are frozen past snapshots or scripted bots. This stops copies from exploiting each other.
- **Live PPO.** `live.py` actors write 64-step fragments. `learn.py` updates the policy and publishes `policy.pt`, and the actors hot-reload it. A session with `sid % 4 == 3` plays greedily, which serves as the evaluation.

## Weights (Hugging Face `mundoamundo/slither-selfplay`)

The HF repo is organized by stage. Its README has the full family tree, and `manifest.json` lists the parent, view, required code and a description for every file.

```
recommended/                 START HERE (all use the current code)
  selfplay_pretrained.pt             pure self-play: v4 update 435, never played a real server
  selfplay_pretrained_trainstate.pt  its full training state (optimizer + league), for resuming self-play
  live_finetuned.pt                  full pipeline: that policy after PPO on real servers (live5 v989)
  live_finetuned_last.pt             full pipeline, last checkpoint (live5 v1006)
1_selfplay_pretrained/       every self-play checkpoint (uNNN = PPO update; ~7.7M decisions each)
  v4_current_view/   u206, u389, u435_latest (+ _trainstate, stats.jsonl)
  v3_old_view/       u683 (parent of live4 AND of v4), u1009_final
  v2_old_net/, v1_old_net/   early runs, older net shapes
2_live_finetuned/            self-play + PPO on real servers (vNNN = live learner update)
  live5_from_selfplay_v4_current_view/   v716, v818 (meat_safe) -> v989 (aggro) -> v1006 (anti-death) + logs/
  live4_from_selfplay_v3_old_view/       v162, v249 (+ trainstate), v286, v388_best (the slither-bot policy) + logs/
  live1_from_selfplay_v2_old_net/        first attempt (historical)
```

The **view** is the observation version, and a policy only works with the code that built its inputs:
- **v4 (current):** everything in `recommended/`, `v4_current_view/` and `live5_*` uses `sp/sim.py`, `sp/train.py` and `live/obs.py`.
- **v3 (old):** `v3_old_view/` and `live4_*` use `sp/sim_v3.py`, `sp/train_v3.py` and `live/obs_v3view.py`, or slither-bot. They load into the current net without error but play badly with v4 inputs.
- **v1 and v2:** these have different net shapes (`sp/train_v2_aggr.py`).

Policy files load with `Net().load_state_dict(ck["sd"] if "sd" in ck else ck)`. Live files are `{ver, sd}`, and self-play files are raw state_dicts. A self-play `*_trainstate.pt` placed at `$SP_ROOT/ckpt.pt` is resumed by `train.py`.

The last 2,000 finished games in each run's log (mixed reward profiles, sampled actions, so not a controlled eval):

| run | median survival | median best length | kills/game |
|---|---|---|---|
| live1 | 42.5 s | 109 | 2.6 |
| live4 (to v249) | 37 s | 125 | 1.8 |
| live5 (to ~v1000) | **103 s** | **463** | **3.9** |

When live4 v388 was saved, its log recorded 67.7 s / 346 / 4.0 kills over its last hour (`live4_v388_best.json`).

## Quickstart

### 1. Watch a policy play (laptop, no GPU, your own connection)

```bash
uv venv --python 3.11 && uv pip install -r requirements.txt && .venv/bin/playwright install chromium
bash scripts/get_weights.sh                      # recommended/ policies, ~30 MB -> weights/   ('policies' = all, 'all' = + train states)
.venv/bin/python live/watch.py                   # full pipeline (recommended/live_finetuned.pt), 'meat_safe' profile; panel shows the action dial + what it sees
.venv/bin/python live/watch.py --policy weights/recommended/selfplay_pretrained.pt   # pure self-play, before real servers
.venv/bin/python live/watch.py --greedy --profile aggro --policy weights/recommended/live_finetuned_last.pt
```

### 2. On the cluster (Tufts HPC or any Slurm cluster with an 8-GPU node)

Everything runs from node-local `/tmp/slither`, because the NFS home directory is small. That directory is wiped when the job ends, so checkpoints only survive if they're backed up (see HF backups below).

```bash
# get a node (adjust partition / gres / time to your allocation)
salloc -p <gpu-partition> --gres=gpu:8 -c 64 --mem=500G -t 3-00:00:00
# on the node, from your clone of this repo:
bash scripts/deploy_node.sh          # code -> /tmp/slither/..., venv, Chromium, starting weights from HF
```

**Self-play**:
```bash
# continue the self-play pretraining exactly where it stopped (v4 u435, optimizer + league):
/tmp/slither/mg/venv/bin/hf download mundoamundo/slither-selfplay recommended/selfplay_pretrained_trainstate.pt --local-dir /tmp/hf \
  && mkdir -p /tmp/slither/sp4 && cp /tmp/hf/recommended/selfplay_pretrained_trainstate.pt /tmp/slither/sp4/ckpt.pt
bash /tmp/slither/sp4/code/launch.sh                       # resumes ckpt.pt if present; otherwise warm-starts from v3 u683 (how v4 began)
SP_INIT= bash /tmp/slither/sp4/code/launch.sh              # raw: from scratch (with no ckpt.pt in /tmp/slither/sp4)
bash /tmp/slither/sp4/code/stop.sh
```
Logs are in `/tmp/slither/sp4/logs/train.log`. Checkpoints go to `/tmp/slither/sp4/{ckpt,policy}.pt` every 10 minutes (`touch /tmp/slither/sp4/SAVE` forces one). Pass `train.py` arguments (`--arenas --snakes --lr ...`) by editing `launch.sh`.

**Real-server fine-tuning** (self-play can keep running alongside on the other GPUs):
```bash
# 1. proxies: one per line, host:port:user:pass (Webshare format) or scheme://user:pass@host:port
cp my_proxies.txt /tmp/slither/proxies.txt
# 2. launch: NP actor processes x 2 proxies x 3 games each (NP=30 -> 180 games, needs 60 proxies); learner on GPU 3
LIVE_INIT=/tmp/slither/sp4/policy.pt NP=30 bash /tmp/slither/live5/code/launch.sh    # = recommended/selfplay_pretrained.pt after deploy
#    continue the full pipeline instead: LIVE_INIT=<downloaded recommended/live_finetuned_last.pt>
bash /tmp/slither/live5/code/stop.sh
```
`init_policy.pt` is copied only if `/tmp/slither/live5/init_policy.pt` doesn't exist yet. Delete `/tmp/slither/live5` to start a fresh run. The current reward-profile mix is `LIVE_MIX` in `live/obs.py`, and learner hyperparameters are at the top of `live/learn.py`.

Editing code: edit in your clone, then run `CODE_ONLY=1 bash scripts/deploy_node.sh` and restart. The launch loops restart crashed processes after 15–20 s, so restarting is usually just `pkill -f learn.py` (or `train.py`).

From a laptop, `sp/push.sh`, `live/push.sh` and `live/nsh 'cmd'` push code or run commands through `srun --overlap` on the job's node. They need `JOB=<slurm id>` and an ssh config with a `Host vg-login` entry for the login node (`SSH_CONFIG`, `CLUSTER_USER` override the defaults).

### Dashboards

Both launch scripts start `web/web.sh`, which serves `/tmp/slither/rl/web` on the node at `127.0.0.1:8773`. `/sp/` shows the self-play curves (survival, length, kills, entropy, KL, GPU use) and sample views. `/live/` shows every live game's frame next to what the policy sees, plus the episode and learner curves.

```bash
ssh -J <you>@<login-node> -L 8773:localhost:8773 <you>@<gpu-node>     # then http://localhost:8773/live/  or  /sp/
```
For a public URL, set `CF_CONFIG=/path/to/cloudflared-config.yml` (your own Cloudflare tunnel pointing at `http://localhost:8773`).

### HF backups

`sp/train.py` and `live/learn.py` back up checkpoints and stats to a Hugging Face *bucket* every 30 minutes. Set `HF_BUCKET=<you>/<bucket>` and put a write token in `/tmp/slither/mg/.hf_token` (or `HF_TOKEN=... bash scripts/deploy_node.sh`). Without these, backups fail harmlessly and training continues. Keep your own copies, because `/tmp` is wiped with the job.

## Where it was left / open threads

- **live5 was the active run.** It went meat_safe (v716–818), then aggro + meat_kill (to v989), then a short anti-death phase (v1006). It stopped on 2026-11-09. Within its logs it's the strongest agent by every measure, but nobody has run a controlled head-to-head against live4 v388 under the same profile yet.
- **Sim-to-real gap.** The physics were measured from the game (see `sp/sim.py` docstring), and v4 fixed body width and added remains. The live view (`obs.py`) rebuilds the sim's observation from the page's own snake/food arrays, so any mismatch between them limits transfer.
- **Scaling live play.** It's bounded by proxies (about 3 games per proxy) and CPU for Chromium. `live/brain.py`, `hub.py`, `sync.py` and `launch_cpu.sh` let browser-only CPU nodes play against the GPU node's policy over HTTP. They're parked and untested at scale.
- `sp/train.py` arguments, the league settings (`--snap_p --pool`) and the reward-profile ranges in `sim.py` were tuned only briefly.

## Credentials (not in this repo)

You need to supply three things yourself:
- the proxy list (`/tmp/slither/proxies.txt`)
- an optional HF write token (`/tmp/slither/mg/.hf_token`)
- an optional Cloudflare tunnel config

`.gitignore` blocks `*token*`, `*creds*`, `proxies*.txt` and `.env`. Don't commit them.
