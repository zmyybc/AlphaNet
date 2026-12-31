# History cleanup: deprecated pretrained weights removed

The repository history was rewritten once to remove deprecated pretrained weight
files that are no longer distributed. No source code, documentation, examples or
tests were changed.

## Why

Seven weight files (about 235 MiB in total) were committed to the repository in
2025 and removed from the working tree later, but they remained reachable in the
Git history. Anyone cloning the repository downloaded them. The current weights
are published as release assets and are not affected; see
[WEIGHTS_LICENSE.md](WEIGHTS_LICENSE.md) and [MODEL_CARDS.md](MODEL_CARDS.md).

## What was removed

| Path | Size |
| --- | --- |
| `pretrained/MATPES/r2scan_1021.ckpt` | 65.4 MiB |
| `pretrained/MATPES/haiku_model_converted/haiku_model.pkl` | 65.1 MiB |
| `pretrained/AQCAT25/aqcat_1021.ckpt` | 24.8 MiB |
| `pretrained/AQCAT25/haiku_model_converted/haiku_model.pkl` | 24.6 MiB |
| `pretrained/OMA/alex_1212.ckpt` | 18.5 MiB |
| `pretrained/OMA/haiku/haiku_params.pkl` | 18.4 MiB |
| `pretrained/OMA/flax_model/flax_model.ckpt` | 18.4 MiB |

The repository size dropped from about 203 MB to about 1.4 MB.

## What this means for you

- **Every commit SHA changed**, including commits after the weights were removed.
  Links to a specific commit or to a file at a specific commit will stop working.
- **Update your clone** instead of merging:

  ```bash
  git fetch origin
  git reset --hard origin/main
  git reflog expire --expire=now --all
  git gc --prune=now
  ```

  Do not run `git pull` and then `git push` from an old clone. That would push
  the old history back.
- **Forks and older clones still contain the removed files.** Rewriting history
  does not change other people's copies.
- **One empty commit was dropped.** The 2025-12-29 commit "Add files via upload"
  only added `pretrained/OMA/alex_1212.ckpt`, so it became empty and was removed.
  All other commits, all tags and the full contribution history are unchanged.
