// Keep only findings with evidence; stop the workflow when the ledger is clean.
const esc = s => String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
const res = $input.first().json;
const findings = (res.report?.findings || []).filter(f => (f.entries || []).length > 0);
if (findings.length === 0) return [];
const lines = findings.map(f => {
  const shown = f.entries.slice(0, 5).join(', ');
  const more = f.entries.length > 5 ? '…' : '';
  return `• <b>${esc(f.title)}</b> [${esc(f.risk)}] : ${f.entries.length} écriture(s) ${shown}${more}`;
});
const message = [
  '<b>Audit Copilot : points à revoir</b>',
  esc(res.report.answer),
  '',
  ...lines,
  '',
  `<i>run ${esc(res.run_id)} · ${Number(res.latency_s).toFixed(1)} s · ${res.prompt_tokens + res.completion_tokens} tokens</i>`,
].join('\n');
return [{ json: { message, findings: findings.length } }];
