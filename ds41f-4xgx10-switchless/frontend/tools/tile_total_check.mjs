// The CONTEXT CACHE tile's total is the whole store and does not move when a tenant takes or returns memory: the tile's code from
// src/dashboard.html, run on two measured states (the prefill's row set out, then held: the pool 10,304 and 8,832 chunks a Spark).
//   node tools/tile_total_check.mjs        exit 0: the same "of N GiB" and the same token total in both states
// On the page before, the total was the pool left after loans: 112.6 against 96.5 GiB (exit 1).
import fs from 'node:fs';
const src = fs.readFileSync(new URL('../src/dashboard.html', import.meta.url), 'utf8');
const i = src.indexOf('      const mm = st.memory, tg = (mm && mm.tenant_groups) || []'), j = src.indexOf('      cap.set(', i);
if (i < 0 || j < 0) { console.log('FAIL: the tile\'s code was not found'); process.exit(1); }
const body = src.slice(i, j);
const one = new Intl.NumberFormat('en-AU', { minimumFractionDigits: 1, maximumFractionDigits: 1 }), whole = new Intl.NumberFormat('en-AU', { maximumFractionDigits: 0 }), mib2 = one;
const gib = (b) => one.format(Number(b) / 2 ** 30), posFmt = (n) => `${(n / 1e6).toFixed(1)}M`, heldKindsText = () => '';
function run(tg, numbers, free) {
  const st = { memory: { store_numbers: 10368, group_numbers: 64, tenant_groups: tg } };
  const p = { numbers, held: numbers - free, free, positions: Math.round(34.0e6 * numbers / 10368), number_bytes: 2916352 };
  const SPARKS = 4, nb = p.number_bytes, pp = { taken: p.held, free: p.free, total: p.held + p.free, images: 0 }, tokTaken = 1e6, sp = { on: true, quarter_slots: 0 }, ss = { held: null };
  let out;
  const used = { set: (...a) => { out = a; } };
  eval(body);
  return out;
}
const out = run([0, 1, 0, 0, 0, 0, 0, 0], 10304, 2243), held = run([0, 1, 0, 0, 23, 0, 0, 0], 8832, 771);
console.log(`row set out:  ${out[0]} ${out[1]}, ${out[2]}`);
console.log(`row set held: ${held[0]} ${held[1]}, ${held[2]}`);
const ok = out[1] === held[1] && out[2] === held[2] && /16\.0 GiB/.test(held[3]) && /prefill/.test(held[3]);
console.log(ok ? 'ok: the same total with the set out and held; the tip names the 16.0 GiB lent to the prefill\'s row set' : 'FAIL: the total moved with the loan, or the tip does not name it');
process.exit(ok ? 0 : 1);
