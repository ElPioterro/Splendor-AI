#!/bin/bash
# Deletes this Hetzner Cloud server (and its auto-created IPs) through the Hetzner API, using the
# project API token in ~/.hcloud_token. Deleting is what stops billing; powering off does not.
TOKEN=$(cat ~/.hcloud_token 2>/dev/null)
[ -n "$TOKEN" ] || { echo "no ~/.hcloud_token: not deleting"; exit 1; }
ID=$(curl -sf http://169.254.169.254/hetzner/v1/metadata/instance-id)
[ -n "$ID" ] || { echo "could not read the server id"; exit 1; }
echo "$(date -u +%H:%M) deleting server $ID"
curl -sf -X DELETE -H "Authorization: Bearer $TOKEN" "https://api.hetzner.cloud/v1/servers/$ID" >/dev/null \
  && echo "delete requested" || echo "DELETE FAILED"
