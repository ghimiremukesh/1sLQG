// Generate the social preview from the project wordmark and the same game data.
import { readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { diagram } from '../homing.mjs';
import { paths } from '../assets/paths.mjs';

const inner = svg => svg.slice(svg.indexOf('>') + 1, svg.lastIndexOf('</svg>'));
const mark = inner(readFileSync(new URL('../assets/mark.svg', import.meta.url), 'utf8'));
const stars = [48,416].map((y, i) =>
  '<g transform="translate(280 ' + y + ')">' +
  '<circle r="31" fill="' + (i ? '#f1f3f6' : '#ffedb5') + '" fill-opacity=".55"/>' +
  '<circle r="22" stroke="' + (i ? '#8998ab' : '#deb05b') + '" fill="' + (i ? '#fbfaf6' : '#fff2cf') + '" stroke-width="1.5"/>' +
  '<path fill="' + (i ? '#8998ab' : '#da8405') + '" d="M0 -13 4 -4.2 13 -3 6.2 3.6 8 12 0 7.4 -8 12 -6.2 3.6 -13 -3 -4 -4.2Z"/></g>'
).join('');
const field = inner(diagram(paths)).replace('DM Sans,Arial,sans-serif','DM Sans 9pt,Helvetica Neue,sans-serif');

const svg =
  '<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630">' +
  '<rect width="1200" height="630" fill="#fbfaf6"/>' +
  '<g transform="translate(60 66)">' + mark + '</g>' +
  '<g fill="#142339" font-family="DM Sans 9pt,Helvetica Neue,sans-serif">' +
  '<text x="114" y="95" font-size="25" font-weight="700" letter-spacing="-.8">Tree Riccati</text>' +
  '<g font-family="Newsreader 16pt 16pt,Georgia,serif" font-size="58" font-weight="475" letter-spacing="-2.5">' +
  '<text x="60" y="211">Differentiable Tree</text>' +
  '<text x="60" y="281">Riccati Methods</text>' +
  '<text x="60" y="351">for Games with</text>' +
  '<text x="60" y="421" font-style="italic" fill="#224cd8">One-Sided Information</text></g>' +
  '<text x="62" y="512" font-size="24" font-weight="600">Mukesh Ghimire    ·    Zhe Xu    ·    Yi Ren</text>' +
  '<text x="62" y="550" font-size="21" fill="#556478">Arizona State University</text></g>' +
  '<g transform="translate(620 83)" fill="none">' + field + stars + '</g></svg>';

const require = createRequire(import.meta.url);
const { Resvg } = require('@resvg/resvg-js');
const woff2 = require('wawoff2');
const fontBuffers = await Promise.all(['dm-sans','newsreader','newsreader-italic'].map(async name => {
  const bytes = readFileSync(new URL('../assets/fonts/' + name + '.woff2', import.meta.url));
  return Buffer.from(await woff2.decompress(bytes));
}));
const font = { loadSystemFonts: false, fontBuffers, defaultFontFamily: 'DM Sans 9pt' };
writeFileSync(new URL('../assets/share.png', import.meta.url), new Resvg(svg, { font }).render().asPng());
