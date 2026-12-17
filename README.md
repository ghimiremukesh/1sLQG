# Tree Riccati project page

This branch serves the [project page](https://ghimiremukesh.github.io/1sLQG/) for *Differentiable Tree Riccati Methods for Games with One-Sided Information*. The [main branch](https://github.com/ghimiremukesh/1sLQG/tree/main) contains the solvers, experiments and Lean proofs.

## Preview and test

The HTML, CSS, JavaScript modules, fonts and media are static files. GitHub Pages serves the root of this branch. Use a local server with byte-range support for video seeking.

~~~sh
npx --yes http-server . -a 127.0.0.1 -p 8000 -c-1
~~~

Open [the local page](http://127.0.0.1:8000/). In a separate terminal run the tests with Node.js 20 or later.

~~~sh
node --test scripts/site.test.mjs
~~~

## Research data

The public source records come from [the research repository at adac516](https://github.com/ghimiremukesh/1sLQG/tree/adac51646f1da5410b1f41a1c5753690cdb0c68a). To refresh the data, pass the path to that checkout as the first argument to each script. Replay conversion requires FFmpeg with libx264.

~~~sh
node scripts/import-data.mjs /path/to/main
sh scripts/import-replays.sh /path/to/main
node --test scripts/site.test.mjs
~~~

- The Hexner illustration reads the two traces in `gallery.json` and `alternatives.json`. Constant-acceleration segments interpolate the recorded states. Beliefs update at completed moves.
- The videos and still frames come from the six public [LQ animations](https://github.com/ghimiremukesh/1sLQG/blob/main/docs/paired-results.md#animation-data). The conversion keeps their original frame timing.
- The [paired checkpoint curves](https://github.com/ghimiremukesh/1sLQG#paired-exploitability) show one Hexner run and five P1 seeds for each other game. The import checks the two deviation gains before aggregating. The [timed comparison](https://github.com/ghimiremukesh/1sLQG/blob/main/docs/cams-comparison.md#pair-exploitability-at-the-final-checkpoint) uses a separate experiment. Its table is set directly in the HTML.
- The preprint link refers to the [earlier work on P1](https://arxiv.org/abs/2605.03112).

## Sharing preview and fonts

The sharing image is prebuilt. To update it, install the two optional rendering packages outside the site directory.

~~~sh
tools=$(mktemp -d)
npm install --prefix "$tools" --no-save --ignore-scripts @resvg/resvg-js@2.6.2 wawoff2@2.0.1
NODE_PATH="$tools/node_modules" node scripts/preview.mjs
~~~

[Newsreader](assets/fonts/newsreader-OFL.txt) and [DM Sans](assets/fonts/dm-sans-OFL.txt) use the SIL Open Font License. The Latin variable font files come from Fontsource 5.3.1.
