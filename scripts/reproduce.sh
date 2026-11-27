#!/usr/bin/env bash
set -eo pipefail

ROOT=$(cd "$(dirname "$0")/.." && pwd)
DEPS="$ROOT/third_party"
mkdir -p "$DEPS"

clone_at () {
  url="$1"; dir="$2"; commit="$3"
  if [ ! -d "$DEPS/$dir/.git" ]; then
    git clone "$url" "$DEPS/$dir"
  fi
  git -C "$DEPS/$dir" fetch --depth 1 origin "$commit" || true
  git -C "$DEPS/$dir" checkout -q "$commit"
  echo "ok: $dir @ $commit"
}

clone_at https://github.com/PaddlePaddle/PaddleCustomDevice.git PaddleCustomDevice d0e25eef753eadf23a2ab4a5d90de4fcca123c74
clone_at https://github.com/pytorch/xla.git torch_xla 1e110020e22b2c342a083c64fbc376f333fd1fbf
clone_at https://github.com/MooreThreads/paddle_musa.git paddle_musa 607ef3c045a88d0cda868771c91e862c052be0da
clone_at https://github.com/PaddlePaddle/Paddle-iluvatar.git Paddle-iluvatar 1700c26618e08a0e5f3f0c0225607e4a2dde0dcb
clone_at https://github.com/PlumBlossomMaid/Paddle-sdaa.git Paddle-sdaa f5ac9de13a054cdcc72edc8c2cc3b382c5d7a968

echo "done. upstream repos are in $DEPS"
