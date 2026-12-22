---
title: Retail Analyst Agent
emoji: 📊
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Multi-agent analyst over a TPC-DS retail warehouse
---

Hosted demo of [retail-analyst-agent](https://github.com/ManiBAJPAI22/retail-analyst-agent):
plain-English questions about a generated TPC-DS retail warehouse, answered by a
planner, a SQL analyst (a LoRA fine-tuned 7B served with vLLM) and a reviewer that
checks every number against the query result. Each answer shows the SQL that ran.

This hosted version answers warehouse questions only: review search is switched off
because the review data (Amazon Reviews 2023) is for research use. Questions are
capped per day, and the model's GPU sleeps between visits, so the first answer after
a pause takes a few minutes.

Settings (Space variables; the key is a secret): `LLM_PROVIDER=vllm`,
`VLLM_BASE_URL`, `VLLM_API_KEY`, `DEMO_DAILY_QUESTIONS`.
