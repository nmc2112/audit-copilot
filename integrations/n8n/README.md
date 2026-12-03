# n8n workflow: weekly audit alert

`audit_alert_workflow.json` runs the Audit Copilot API every Monday at 8:00 (or by hand),
keeps only findings backed by flagged entries, and sends a short alert to Telegram.
If the ledger is clean, the workflow stops and nothing is sent.

```
Schedule / manual → question → POST /analyze (3 retries) → summarize findings (JS) → Telegram
```

Setup:
1. Run n8n locally: `npx n8n` (or `docker run -it --rm -p 5678:5678 -v n8n_data:/home/node/.n8n docker.n8n.io/n8nio/n8n`), open http://localhost:5678.
2. Workflows → Import from file → `audit_alert_workflow.json`.
3. Create a Telegram bot with @BotFather, add its token as a Telegram credential on the last node,
   and replace `REPLACE_WITH_YOUR_CHAT_ID` with your chat id.
4. Execute the workflow.
