import { curves } from './assets/curves.mjs';
import { chart, score } from './chart.mjs';
import { paths } from './assets/paths.mjs';
import { beliefAt, diagram, marker, tracks, trajectory } from './homing.mjs';

const byId = id => document.getElementById(id);
const show = element => { element.hidden = false; };
const setProgress = (range, fraction) => {
  range.value = Math.round(fraction * 1000);
  range.style.setProperty('--progress', (fraction * 100) + '%');
};
const setPlayback = (button, playing, name) => {
  button.querySelector('use').setAttribute('href', playing ? '#pause' : '#play');
  button.setAttribute('aria-label', name);
};

function initHoming() {
  const figure = byId('homing'), scene = byId('scene');
  const clock = byId('clock'), range = byId('time'), button = byId('run');
  const belief = byId('belief'), goal = byId('goal');
  const targetButtons = figure.querySelectorAll('[data-target]');
  let target = 'a', time = 1, frame, start;
  scene.innerHTML = diagram(paths);
  const trackGroup = byId('tracks');
  const secondsPerReplay = 7;

  function render(t) {
    time = Math.max(0, Math.min(1, t));
    const data = paths[target];
    for (let n = 0; n < 2; n++) {
      byId('trail' + n).setAttribute('d', trajectory(data, n, time));
      byId('plane' + n).setAttribute('transform', marker(data, n, time));
    }
    trackGroup.querySelectorAll('[data-k]').forEach(dot => {
      dot.setAttribute('opacity', Number(dot.dataset.k) * data.dt <= time + 1e-9 ? '1' : '.24');
    });
    setProgress(range, time);
    const p = beliefAt(data, time);
    const label = p > .999 ? '>99.9%' : (100 * p).toFixed(1) + '%';
    const seconds = time.toFixed(2);
    clock.textContent = seconds + ' s';
    belief.textContent = label;
    range.setAttribute('aria-valuetext', seconds + ' seconds. P2’s belief in target ' + target.toUpperCase() + ' is ' + label.replace('>', 'above '));
  }
  function pause() {
    cancelAnimationFrame(frame);
    frame = undefined;
    setPlayback(button, false, time >= 1 ? 'Replay Hexner’s game' : 'Play Hexner’s game');
  }
  function tick(now) {
    render((now - start) / (secondsPerReplay * 1000));
    if (time >= 1) pause();
    else frame = requestAnimationFrame(tick);
  }
  function play() {
    if (time >= 1) render(0);
    start = performance.now() - time * secondsPerReplay * 1000;
    setPlayback(button, true, 'Pause Hexner’s game');
    frame = requestAnimationFrame(tick);
  }
  button.addEventListener('click', () => frame === undefined ? play() : pause());
  range.addEventListener('input', () => {
    render(Number(range.value) / 1000);
    pause();
  });
  for (const choice of targetButtons) {
    choice.addEventListener('click', () => {
      if (choice.dataset.target === target) return;
      target = choice.dataset.target;
      for (const b of targetButtons) b.setAttribute('aria-pressed', String(b === choice));
      goal.textContent = target.toUpperCase();
      trackGroup.innerHTML = tracks(paths, target, time);
      render(time);
    });
  }
  document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
  show(figure.querySelector('.targets'));
  show(figure.querySelector('.transport'));
  show(figure.querySelector('.belief'));
  show(figure.querySelector('.hint'));
  render(1);
  pause();
}

const observations = {
  landing: byId('observation').textContent,
  navigation: 'The two paths stay close for most of the game. After 22 of 25 moves, P2 assigns only 50.6% probability to the true landmark. On move 23, this rises above 99.9%.',
  cartpole: 'The same control costs P1 four times as much on the right as it does on the left. The first force nearly reveals the cost. The bars share a scale, so P2’s small disturbance is also given in millinewtons.',
  manipulation: 'The two grippers move a single object. P1’s first command discloses its desired shift and yaw. The outline marks the desired pose. The arm links are schematic.',
  'flight-bullet': 'P1 knows its destination. On these paths in the coupled flight model, P2’s belief in the true destination first exceeds 99% on move 18 of 30.',
  'flight-landing': 'P2’s belief in the true destination first exceeds 99% on move 28 of 30. This model shares the dynamics of coupled flight. The tracking weights and P2’s objective both change.'
};

function initReplays() {
  const video = byId('replay'), observation = byId('observation');
  const list = document.querySelector('.game-list');
  const buttons = list.querySelectorAll('[data-game]');
  const notice = document.querySelector('.video-failure');
  function reportFailure() {
    show(notice);
    playback();
  }
  function tryPlay() {
    video.play().catch(error => {
      // A rapid change of game cancels an outstanding play request.
      if (error.name !== 'AbortError' && error.name !== 'NotAllowedError') reportFailure();
      else playback();
    });
  }
  const slider = byId('video-time'), button = byId('video-run'), clock = byId('video-clock');
  const format = t => Math.floor(t / 60) + ':' + String(Math.floor(t % 60)).padStart(2, '0');
  function progress() {
    const t = video.currentTime || 0, duration = video.duration || 0;
    slider.disabled = !duration;
    setProgress(slider, duration ? t / duration : 0);
    clock.textContent = format(t);
    slider.setAttribute('aria-valuetext', format(t) + ' of ' + format(duration));
  }
  function playback() {
    const playing = !video.paused && !video.ended;
    setPlayback(button, playing, playing ? 'Pause replay' : 'Play replay');
  }
  function toggle() {
    if (video.paused) {
      if (video.ended) video.currentTime = 0;
      tryPlay();
    } else video.pause();
  }
  for (const choice of buttons) {
    choice.addEventListener('click', () => {
      if (choice.getAttribute('aria-pressed') === 'true') return;
      const game = choice.dataset.game;
      for (const b of buttons) b.setAttribute('aria-pressed', String(b === choice));
      video.pause();
      notice.hidden = true;
      byId('alternate').href = 'https://github.com/ghimiremukesh/1sLQG/blob/main/docs/assets/gallery/' + game + '.gif';
      video.poster = 'assets/replays/' + game + '.png';
      video.src = 'assets/replays/' + game + '.mp4';
      byId('full').href = video.src;
      video.setAttribute('aria-label', choice.textContent + ' trajectories for two private types');
      observation.textContent = observations[game];
      progress();
      if (!matchMedia('(prefers-reduced-motion: reduce)').matches) tryPlay();
    });
  }
  slider.addEventListener('input', () => {
    if (!video.duration) return;
    video.pause();
    video.currentTime = video.duration * Number(slider.value) / 1000;
    progress();
  });
  button.addEventListener('click', toggle);
  video.addEventListener('click', toggle);
  for (const event of ['timeupdate', 'durationchange', 'loadedmetadata', 'seeked']) video.addEventListener(event, progress);
  for (const event of ['play', 'pause', 'ended']) video.addEventListener(event, playback);
  document.addEventListener('visibilitychange', () => { if (document.hidden) video.pause(); });
  video.addEventListener('error', reportFailure);
  video.addEventListener('playing', () => { notice.hidden = true; });
  if (video.error) reportFailure();
  video.controls = false;
  show(list);
  show(document.querySelector('.cinema .transport'));
  progress();
  playback();
}

initHoming();
initReplays();

function initCurves() {
  const grid = byId('grid'), scores = byId('scores'), plot = byId('plot');
  const draw = () => { plot.innerHTML = chart(curves[grid.value], Math.max(280, plot.clientWidth)); };
  function update() {
    const { lower, points } = curves[grid.value];
    const hexner = grid.value === 'hexner';
    const title = lower ? 'Lower bound on pair exploitability' : 'Exact pair exploitability';
    const first = score(points[0][1]), last = score(points.at(-1)[1]);
    scores.classList.toggle('lower', lower);
    byId('score-type').textContent = title;
    byId('endpoints').textContent = first + ' → ' + last;
    byId('score-note').textContent = hexner
      ? 'One run with a learned initial dual vector. The vertical axis uses a log scale.'
      : (lower
        ? 'Five P1 seeds share one learned P2 policy. '
        : 'We hold P2’s exact dual feedback fixed across five P1 seeds. ') +
        'The line shows the mean on a log scale. Shading spans the five runs.';
    draw();
  }
  show(scores);
  show(byId('curve-choice'));
  grid.addEventListener('change', update);
  update();
  if (typeof ResizeObserver !== 'undefined') {
    new ResizeObserver(draw).observe(plot);
  } else window.addEventListener('resize', draw);
}
initCurves();
