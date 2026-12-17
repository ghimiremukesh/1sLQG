// Paired checkpoints, with linear training time in updates and a log score axis.
const sup = number => String(number).split('').map(c => c === '-' ? '⁻' : '⁰¹²³⁴⁵⁶⁷⁸⁹'[c]).join('');
export function score(v) {
  if (v >= .001) return String(+v.toPrecision(3));
  const [base, exp] = v.toExponential(2).split('e');
  return Number(base) + ' × 10' + sup(Number(exp));
}

export function chart({points, lower}, width) {
  const left = 43, right = width - 23, top = 17, bottom = width < 480 ? 186 : 218;
  const exponent = index => points.map(point => Math.log10(point[index]));
  const low = Math.floor(Math.min(...exponent(2))), high = Math.ceil(Math.max(...exponent(3)));
  const last = points.at(-1)[0];
  const x = step => left + step / last * (right - left);
  const yLog = log => top + (high - log) / (high - low) * (bottom - top);
  const at = (point, i) => x(point[0]).toFixed(2) + ',' + yLog(Math.log10(point[i])).toFixed(2);
  const coords = i => points.map(p => at(p,i));
  const ink = lower ? '#b24221' : '#224cd8';
  const lines = [];
  for (let l = low; l <= high; l++) {
    const y = yLog(l);
    const tick = l === 0 ? '1' : l === 1 ? '10' : '10' + sup(l);
    lines.push('<path d="M' + left + ' ' + y + 'H' + right + '" stroke="#d8dde4"/>' +
      '<text x="' + (left - 11) + '" y="' + (y + 4) + '" text-anchor="end">' + tick + '</text>');
  }
  const ticks = (last === 300 || last === 1500) ? 3 : 4;
  for (let n = 0; n <= ticks; n++) {
    const step = last * n / ticks;
    lines.push('<text x="' + x(step) + '" y="' + (bottom + 23) + '" text-anchor="middle">' + step + '</text>');
  }
  return '<svg viewBox="0 0 ' + width + ' ' + (bottom + 57) + '" aria-hidden="true" fill="#536279" font-size="13">' +
    lines.join('') +
    '<text x="' + (left + right) / 2 + '" y="' + (bottom + 49) + '" text-anchor="middle">Training updates</text>' +
    '<polygon fill="' + ink + '" fill-opacity=".15" points="' + coords(2).concat(coords(3).reverse()).join(' ') + '"/>' +
    '<polyline points="' + coords(1).join(' ') + '" fill="none" stroke="' + ink + '" stroke-width="2.6" stroke-linejoin="round"/>' +
    points.map((p,i) => '<circle transform="translate(' + at(p,1) + ')" r="' + (i === points.length-1 || !i ? 4.6 : 2.4) + '" fill="' + ink + '"/>').join('') +
    '</svg>';
}
