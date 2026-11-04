#!/bin/sh
if grep -q -- '--force'; then
  echo "force pushes are not allowed in this repository" >&2
  exit 2
fi
