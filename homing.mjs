// Piecewise constant acceleration. State order is (x,y,vx,vy) for each player.
// Use the same scale for both axes. All distances below are in SVG units.
export const origin = [280, 232];
const unit = 184;
const round = x => Math.round(x * 1e3) / 1e3;
const screen = (x, y) => [round(origin[0] + unit * x), round(origin[1] - unit * y)];

export function stateAt(data, player, time) {
  const i = player * 4;
  const k = Math.min(data.x.length - 2, Math.floor(time / data.dt + 1e-9));
  const t = time - k * data.dt;
  const row = data.x[k], next = data.x[k + 1];
  const axis = j => {
    const v = row[j + 2], a = (next[j + 2] - v) / data.dt;
    return [row[j] + t * (v + 0.5 * a * t), v + a * t];
  };
  const [x, vx] = axis(i), [y, vy] = axis(i + 1);
  const angle = time === 0 ? player * 180 : Math.atan2(-vy, vx) * 180 / Math.PI;
  return { point: screen(x, y), angle: round(angle) };
}

export function beliefAt(data, time) {
  return data.p[Math.floor(time / data.dt + 1e-9)];
}

// Each quadratic segment is specified by its starting velocity and its
// endpoint. Partial segments use only the elapsed part of that move.
export function trajectory(data, player, time) {
  let d = 'M' + stateAt(data, player, 0).point;
  for (let k = 0; k < data.x.length - 1 && k * data.dt < time - 1e-9; k++) {
    const row = data.x[k], i = 4 * player;
    const duration = Math.min(data.dt, time - k * data.dt);
    const control = screen(row[i] + row[i + 2] * duration / 2, row[i + 1] + row[i + 3] * duration / 2);
    const end = stateAt(data, player, k * data.dt + duration).point;
    d += 'Q' + control + ' ' + end;
  }
  return d;
}

export function marker(data, player, time) {
  const { point, angle } = stateAt(data, player, time);
  return 'translate(' + point + ') rotate(' + angle + ')';
}

const colors = ['#214ee4', '#df4d2a'];
const darks = ['#122fa0', '#a32913'];
const lights = ['#608aff', '#ff8453'];
function plane(player, data, time) {
  return '<g id="plane' + player + '" transform="' + marker(data, player, time) + '">' +
    '<path d="M24 0 -16 -16 -10 0 -16 16Z" fill="' + colors[player] + '" stroke="#fffef9" stroke-linejoin="round" stroke-width="4"/>' +
    '<path d="M24 0 -16 -16 -10 0 -16 16Z" fill="' + colors[player] + '"/>' +
    '<path d="M24 0 -16 -16 -6 -3Z" fill="' + lights[player] + '"/>' +
    '<path d="M24 0 -10 0 -16 16Z" fill="' + darks[player] + '"/>' +
    '<path d="M24 0 -10 0 -6 -3Z" fill="#fff" opacity=".42"/></g>';
}

function contours(y) {
  const rings = [25, 33, 43, 57, 75, 97, 124, 157, 196, 242, 294];
  return '<g transform="translate(280 ' + y + ')" fill="none" stroke="#8094b7">' +
    rings.map((r, i) => '<circle r="' + r + '" opacity="' + (0.37 - i * 0.026).toFixed(2) + '" stroke-width=".8"/>').join('') + '</g>';
}

function guideMarks() {
  let marks = '';
  for (const x of [50, 142, 234, 326, 418, 510]) {
    for (const y of [48, 140, 324, 416]) {
      marks += '<path d="M' + (x - 3) + ' ' + y + 'h6m-3 -3v6"/>';
    }
  }
  return '<g stroke="#b9c4d4" stroke-width="1">' + marks + '</g>';
}

export function tracks(paths, target, time) {
  const current = paths[target], other = paths[target === 'a' ? 'b' : 'a'];
  const players = [0, 1];
  return players.map(n => {
    let marks = '';
    for (let k = 0; k < current.x.length - 1; k++) {
      const [x, y] = stateAt(current, n, k * current.dt).point;
      if (k === 1) continue; // First two samples are too close to resolve.
      marks += '<circle data-k="' + k + '" cx="' + x + '" cy="' + y + '" r="' + (k === 0 ? 5 : 3) + '" fill="#fcfbf7" stroke-width="2"/>';
    }
    return '<g fill="none" stroke="' + colors[n] + '" stroke-linecap="round">' +
      '<path d="' + trajectory(other, n, 1) + '" stroke-dasharray="4 6" stroke-width="2.4" opacity=".46"/>' +
      '<path d="' + trajectory(current, n, 1) + '" stroke-width="2.4" opacity=".19"/>' +
      '<path id="trail' + n + '" d="' + trajectory(current, n, time) + '" stroke-width="3.7"/>' +
      marks + '</g>';
  }).join('') + players.map(n => plane(n, current, time)).join('');
}

export function diagram(paths) {
  return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 560 464" fill="none" aria-hidden="true">' +
    '<defs>' +
    '<pattern id="points" x="4" y="2" width="11.5" height="11.5" patternUnits="userSpaceOnUse"><circle cx=".95" cy=".95" r=".78" fill="#adbcd0" opacity=".59"/></pattern>' +
    '<radialGradient id="wash"><stop offset="0.4" stop-color="#fff"/><stop offset="0.78" stop-color="#fff" stop-opacity=".88"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></radialGradient>' +
    '<mask id="fade"><ellipse cx="280" cy="232" rx="303" ry="270" fill="url(#wash)"/></mask>' +
    '</defs>' +
    '<g mask="url(#fade)"><path fill="url(#points)" d="M0 0h560v464H0z"/>' +
    contours(48) + contours(416) + guideMarks() +
    '<path d="M0 232H560M280 0V464" stroke="#aab9cf" stroke-dasharray="3 5" stroke-width="1.1"/>' +
    '<path d="M273 232h14m-7 -7v14" stroke="#8598b6" stroke-width="1.4"/></g>' +
    '<g font-family="DM Sans,Arial,sans-serif" text-anchor="middle" font-weight="600" font-size="14">' +
    '<g fill="#2146cf"><text x="75" y="194" font-size="22" font-weight="700">P1</text><text x="75" y="213">Informed</text></g>' +
    '<g fill="#be3b1d"><text x="485" y="194" font-size="22" font-weight="700">P2</text><text x="485" y="213">Uninformed</text></g></g>' +
    '<g id="tracks">' + tracks(paths, 'a', 1) + '</g></svg>';
}

export function staticDiagram(paths) {
  // The same illustration is available without JavaScript.
  return diagram(paths).replace('</svg>', '<circle cx="280" cy="48" r="13" fill="#f6ac23" stroke="#b07610" stroke-width="2"/>' +
    '<circle cx="280" cy="416" r="12" fill="#fcfbf7" stroke="#718096" stroke-width="2"/></svg>\n');
}
