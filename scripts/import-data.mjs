import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { strict as assert } from 'node:assert';
import { staticDiagram } from '../homing.mjs';

const root = process.argv[2];
if (!root) throw new Error('Pass the path to the main checkout');
const records = join(root, 'results', 'simultaneous');
const data = {};
for (const [target, name, type] of [['a', 'gallery', 2], ['b', 'alternatives', 1]]) {
  const { x, p, dt, type: found } = JSON.parse(readFileSync(join(records, name + '.json'), 'utf8')).hexner;
  assert.equal(found, type);
  assert.equal(x.length, 11);
  assert.equal(dt, 0.1);
  assert.equal(p.findIndex(v => v > 0.99), 6);
  data[target] = { x, p, dt };
}
const moduleText = '// Extracted from the two recorded Hexner trajectories by scripts/import-data.mjs.\n' +
  'export const paths = ' + JSON.stringify(data, null, 2) + ';\n';
writeFileSync(new URL('../assets/paths.mjs', import.meta.url), moduleText);
writeFileSync(new URL('../assets/homing.svg', import.meta.url), staticDiagram(data));

// Aggregate each checkpoint before plotting. All scores refer to frozen pairs.
const curves = {};
for (const file of ['hexner/paired-initialization', 'joint/navigation', 'joint/flight-bullet',
  'joint/manipulation', 'one/landing', 'one/cartpole', 'one/flight-landing']) {
  const result = JSON.parse(readFileSync(join(records, file + '.json'), 'utf8'));
  const rows = result.rows || result;
  const key = file.startsWith('hexner/') ? 'hexner' : file.split('/')[1];
  const lower = file.startsWith('one/');
  const points = [];
  for (const step of [...new Set(rows.map(r => r.step))].sort((a, b) => a - b)) {
    const batch = rows.filter(r => r.step === step);
    assert.equal(batch.length, key === 'hexner' ? 1 : 5);
    assert.equal(new Set(batch.map(r => r.seed)).size, batch.length);
    const values = batch.map(r => {
      const value = lower ? r.exploitability_lower : r.exploitability;
      const sum = lower ? r.p1_found + r.p2 : r.p1_gain + r.p2_gain;
      assert.ok(Math.abs(sum / 2 - value) < 1e-10 && value > 0);
      return value;
    });
    const mean = values.reduce((a,b) => a+b) / batch.length;
    points.push([step, mean, Math.min(...values), Math.max(...values)]);
  }
  curves[key] = { lower, points };
}
const chartModule = '// Columns: optimizer update, mean pair exploitability, minimum and maximum across runs.\n' +
  'export const curves = {\n' + Object.entries(curves).map(([key, value]) =>
    '  ' + JSON.stringify(key) + ': ' + JSON.stringify(value)).join(',\n') + '\n};\n';
writeFileSync(new URL('../assets/curves.mjs', import.meta.url), chartModule);
