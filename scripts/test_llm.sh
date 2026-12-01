#!/bin/bash
API_KEY=$(python -c 'import yaml; print(yaml.safe_load(open("LLMs/secrets.yaml"))["qwen_8b"]["api_key"])')

echo "Testing Qwen3-8B at localhost:4000 ..."
curl -s --max-time 60 \
  -X POST http://localhost:4000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $API_KEY" \
  -d '{"model":"Qwen/Qwen3-8B","messages":[{"role":"user","content":"Say hi"}],"max_tokens":5}' \
  | python -m json.tool 2>/dev/null || echo "No response / timeout"
