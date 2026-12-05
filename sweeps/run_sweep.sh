#!/usr/bin/env bash
set -uo pipefail

cd /storage/pxndey/dl-p2/starter

{
  /storage/pxndey/dl-p2/.ray-venv/bin/python -u ray_sweep.py
  echo "EXIT:$?"
} > /storage/pxndey/dl-p2/sweeps/sweep.log 2>&1
