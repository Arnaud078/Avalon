---
name: repo-reorg
description: Preserve local branches, synchronize main with origin/main, and build a clean Podman image without losing dirty work. Use when reorganizing a fork or rebuilding avalon:latest.
---

# Repository reorganization

## Inspect and preserve

Read `AGENTS.md` and the relevant skill guidance before changing refs. Never commit, push, stash, reset, or clean changes without explicit approval.

```sh
git status --short --branch
git worktree list
git remote -v
git fetch origin
```

If SSH authentication fails, fetch the same remote over HTTPS and update `origin/main` explicitly. Do not silently switch to another remote.

Keep feature work on its existing branch. Leave dirty changes in that branch's worktree unless the user explicitly asks for a commit. If `main` has unique commits, preserve its tip on an unused backup branch:

```sh
git branch backup/main-pre-origin-sync main
```

## Align main

Check the divergence before moving the ref:

```sh
git rev-list --left-right --count main...origin/main
```

Only update `main` when it is not checked out in another worktree:

```sh
git update-ref refs/heads/main refs/remotes/origin/main
git rev-parse main origin/main
```

The two revisions must be identical. Never force-update a checked-out branch.

## Build from main

Create a separate clean worktree so dirty feature work is not included in the image:

```sh
git worktree add --detach /home/arnaud/tmp/avalon-main main
podman build -t avalon:latest --target server \
  --build-arg ROCM_DOCKER_ARCH=gfx1030 \
  -f /home/arnaud/tmp/avalon-main/.devops/rocm.Dockerfile \
  /home/arnaud/tmp/avalon-main
```

Use the CPU Dockerfile instead only when a CPU-only image is explicitly requested. For this workstation, use `gfx1030`; the default multi-architecture ROCm build can hit architecture-specific assertions. Do not deploy the image or restart a service as part of the build.

Verify the image and the original worktree:

```sh
podman image exists avalon:latest
podman run --rm --entrypoint /app/llama-server avalon:latest --version
git status --short --branch
```
