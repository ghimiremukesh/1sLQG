import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { curves } from '../assets/curves.mjs';
import { paths } from '../assets/paths.mjs';
import { chart } from '../chart.mjs';
import { beliefAt, origin, stateAt, staticDiagram, trajectory } from '../homing.mjs';

const file = name => new URL('../' + name, import.meta.url);
const text = name => readFileSync(file(name), 'utf8');
const html = text('index.html');
const games = [...html.matchAll(/data-game="([^"]+)"/g)].map(m => m[1]);

test('the illustration reproduces both public state histories at every decision', () => {
  for (const [target, data] of Object.entries(paths)) {
    for (let player = 0; player < 2; player++) {
      const i = player * 4;
      data.x.forEach((row, k) => {
        const t = k * data.dt;
        const {point} = stateAt(data, player, t);
        assert.ok(Math.abs(point[0] - origin[0] - row[i] * 184) < .001);
        assert.ok(Math.abs(point[1] - origin[1] + row[i+1] * 184) < .001);
        const path = trajectory(data, player, t);
        assert.equal((path.match(/Q/g) || []).length, k);
        assert.doesNotMatch(path, /NaN|undefined/);
      });
      const sign = target === 'a' ? 1 : -1;
      const turn = player === 0 ? 5 : 6;
      assert.ok(Math.abs(data.x[turn][i+3]) < .0001);
      assert.ok(sign * data.x[turn+1][i+3] > .2);
    }
  }
  assert.equal(staticDiagram(paths), text('assets/homing.svg'));
});

test('P2 learns from completed moves only', () => {
  for (const data of Object.values(paths)) {
    for (let k = 0; k < 10; k++) {
      assert.equal(beliefAt(data, k / 10), data.p[k]);
      assert.equal(beliefAt(data, k / 10 + .099), data.p[k]);
    }
    assert.ok(Math.abs(beliefAt(data, .599) - .5) < .0001);
    assert.ok(beliefAt(data, .6) > .999);
  }
});

test('curves reproduce the seven published endpoints and their bound status', () => {
  // The reference values are rounded in the public paired table.
  const expected = {
    hexner: [0.21965, 9.768e-6, false],
    navigation: [0.14568, 1.892e-6, false],
    cartpole: [5.850e-6, 1.762e-9, true],
    'flight-bullet': [0.006338, 7.088e-5, false],
    manipulation: [0.0001579, 1.146e-8, false],
    landing: [2.01586, 0.14940, true],
    'flight-landing': [0.40825, 0.01358, true]
  };
  assert.deepEqual(Object.keys(curves).sort(), Object.keys(expected).sort());
  for (const [key, [initial, final, lower]] of Object.entries(expected)) {
    const curve = curves[key], rows = curve.points;
    assert.equal(curve.lower, lower, key);
    assert.equal(rows[0][0], 0);
    assert.ok(Math.abs(rows[0][1] / initial - 1) < .0005, key);
    assert.ok(Math.abs(rows.at(-1)[1] / final - 1) < .0005, key);
    rows.forEach(([step, value, min, max], i) => {
      if (i) assert.ok(step > rows[i-1][0]);
      assert.ok(min > 0 && min <= value && value <= max, key);
    });
    for (const width of [280, 650]) {
      const svg = chart(curve, width);
      assert.doesNotMatch(svg, /NaN|Infinity|undefined/);
      assert.equal([...svg.matchAll(/<circle /g)].length, rows.length);
    }
  }
});

test('internal links, labels, scripts, fonts and playback sources are present', () => {
  const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map(m => m[1]);
  assert.equal(new Set(ids).size, ids.length);
  for (const [, source] of html.matchAll(/(?:src|poster|href)="([^"]+)"/g)) {
    if (source.startsWith('#')) assert.ok(ids.includes(source.slice(1)),source);
    else if (!source.startsWith('https://')) assert.ok(existsSync(file(source)),source);
  }
  for (const [, target] of html.matchAll(/(?:for|aria-describedby|aria-labelledby)="([^"]+)"/g)) {
    assert.ok(ids.includes(target),target);
  }
  for (const [, path] of text('project.css').matchAll(/url\("([^"]+)"\)/g)) assert.ok(existsSync(file(path)),path);
  assert.match(text('replays.html'), /url=\.\/#experiments/);
  assert.equal(new Set(games).size,6);
  assert.deepEqual(['hexner', ...games].sort(),Object.keys(curves).sort());
  for (const key of Object.keys(curves)) {
    assert.ok(html.includes('<option value="' + key + '">'), key);
  }
  for (const game of games) {
    const base = 'assets/replays/' + game;
    assert.equal(readFileSync(file(base + '.mp4')).toString('ascii',4,8),'ftyp');
    const png = readFileSync(file(base + '.png'));
    assert.deepEqual([png.readUInt32BE(16),png.readUInt32BE(20)], [960,510]);
  }
  const share = readFileSync(file('assets/share.png'));
  assert.deepEqual([share.readUInt32BE(16),share.readUInt32BE(20)], [1200,630]);
});

test('the stated median comparison follows from both sets of bounds', () => {
  const rows = [...html.matchAll(/<tr(?: class="ours")?><th scope="row">.*?<\/th><td>(.*?)<\/td><td>(.*?)<\/td>/g)];
  assert.equal(rows.length,3);
  const upper = [5.14e-5,8.24];
  assert.equal(rows[0][1], '≤ 5.14 × 10<sup>−5</sup>');
  assert.equal(rows[0][2], '[0.214, 8.24]');
  for (let i = 1; i <= 2; i++) {
    for (let j = 0; j < 2; j++) {
      const cell = rows[i][j+1];
      assert.ok(cell.startsWith('≥ '));
      assert.ok(Number(cell.slice(2)) >= 3 * upper[j]);
    }
  }
});
