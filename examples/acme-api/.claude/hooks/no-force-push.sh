#!/bin/sh
if grep -E -q '(^|[[:space:]])(-f|--force)([[:space:]]|$)'; then
  echo "force pushes are not allowed in this repository" >&2
  exit 2
fi
