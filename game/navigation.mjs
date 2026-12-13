// Inference and game rules for the released, two-landmark MPE2 navigation task.
const clamp = (x, limit = 1) => Math.max(-limit, Math.min(limit, x));
const sigmoid = (x) => 1 / (1 + Math.exp(-x));
const sum = (x) => x.reduce((a, b) => a + b, 0);

export function loadPolicies(manifest, buffer) {
  const values = new Float32Array(buffer);
  return Object.fromEntries(
    Object.entries(manifest.policies).map(([name, model]) => {
      const tensors = {};
      for (const [key, [offset, shape]] of Object.entries(model.tensors)) {
        const length = shape.reduce((a, b) => a * b, 1);
        tensors[key] = values.subarray(offset, offset + length);
        if (tensors[key].length !== length)
          throw new Error("Incomplete policy weights.");
      }
      return [name, { ...model, name, tensors }];
    }),
  );
}

function affine(x, w, b) {
  return Array.from(b, (bias, row) => {
    let z = bias;
    for (let j = 0; j < x.length; j++) z += w[row * x.length + j] * x[j];
    return z;
  });
}
function layer(t, key, x) {
  return affine(x, t[key + ".weight"], t[key + ".bias"]);
}
function softmax(x) {
  const max = Math.max(...x),
    e = x.map((v) => Math.exp(v - max)),
    total = sum(e);
  return e.map((v) => v / total);
}
function posterior(prior, likelihood) {
  return softmax(prior.map((p, i) => Math.log(p) + Math.log(likelihood[i])));
}

export function treeAction(model, state, belief, stepsLeft, kind, uniform) {
  const t = model.tensors,
    silu = (x) => x * sigmoid(x);
  const h = layer(t, "0", [...state, ...belief]).map(silu);
  const logits = layer(t, "4", layer(t, "2", h).map(silu));
  const depth = Math.min(stepsLeft, model.depth),
    stride = 2 ** model.depth;
  const alpha = (k, n) => {
    const offset = 4 * (k * stride + n);
    const a = [
      softmax(logits.slice(offset, offset + 2)),
      softmax(logits.slice(offset + 2, offset + 4)),
    ];
    if (model.signal === "nonrevealing") {
      const pooled = a[0].map((v, j) => (v + a[1][j]) / 2);
      return [pooled, pooled];
    }
    return a;
  };
  const child = (p, a, branch) => {
    const m = p.map((v, i) => v * a[i][branch]),
      weight = sum(m);
    return { weight, belief: weight <= 1e-8 ? p : m.map((v) => v / weight) };
  };
  // Type-independent Hessians make the feedback gain common to all edges.
  // Only the linear term depends on the descendant mean of the terminal goal.
  function meanLeft(k, n, p) {
    if (k === depth) return p[0];
    const a = alpha(k, n);
    return sum(
      [0, 1].map((j) => {
        const next = child(p, a, j);
        return next.weight * meanLeft(k + 1, 2 * n + j, next.belief);
      }),
    );
  }
  const root = alpha(0, 0),
    [kp, kv] = model.gains[depth - 1];
  const commands = [0, 1].map((j) => {
    const left = meanLeft(1, j, child(belief, root, j).belief);
    const target = [0.75 - 1.5 * left, 0.55];
    return target.map((z, i) => clamp(kp * (state[i] - z) + kv * state[i + 2]));
  });
  if (
    Math.max(...commands[0].map((v, i) => Math.abs(v - commands[1][i]))) < 0.002
  ) {
    commands[1][0] = commands[0][0] + (commands[0][0] <= 0 ? 0.004 : -0.004);
  }
  const j = uniform < root[kind][0] ? 0 : 1;
  return {
    command: commands[j],
    posterior: posterior(
      belief,
      root.map((row) => row[j]),
    ),
  };
}

export function actorAction(
  model,
  state,
  previous,
  prior,
  initial,
  remaining,
  hidden,
  kind,
  normal,
) {
  const t = model.tensors,
    recurrent = model.name === "recurrent";
  const features = [
    ...state,
    ...previous,
    remaining,
    ...(recurrent ? initial : prior),
  ];
  let h = layer(t, "encoder.0", features).map(Math.tanh);
  if (recurrent) {
    const a = affine(h, t["memory.weight_ih"], t["memory.bias_ih"]);
    const b = affine(hidden, t["memory.weight_hh"], t["memory.bias_hh"]);
    const width = hidden.length;
    h = hidden.map((old, i) => {
      const reset = sigmoid(a[i] + b[i]),
        keep = sigmoid(a[i + width] + b[i + width]);
      const candidate = Math.tanh(a[i + 2 * width] + reset * b[i + 2 * width]);
      return (1 - keep) * candidate + keep * old;
    });
  }
  const means = [0, 1].map((i) =>
    layer(
      t,
      "mean",
      layer(t, "condition.0", [...h, +(i === 0), +(i === 1)]).map(Math.tanh),
    ),
  );
  const sigma = Array.from(t.log_std, (x) =>
    Math.exp(Math.max(-3, Math.min(0.5, x))),
  );
  const command = means[kind].map((m, i) =>
    clamp(Math.tanh(m + sigma[i] * normal[i]), 1 - 1e-12),
  );
  const z = command.map(Math.atanh);
  const logp = means.map(
    (m, j) =>
      Math.log(prior[j]) -
      0.5 * sum(m.map((v, i) => ((z[i] - v) / sigma[i]) ** 2)),
  );
  return { command, posterior: softmax(logp), hidden: h };
}

export function advance(state, u, v) {
  const out = [...state];
  for (const [start, force] of [
    [0, u],
    [4, v],
  ])
    for (let i = 0; i < 2; i++) {
      out[start + i] += 0.1 * state[start + 2 + i];
      out[start + 2 + i] = 0.75 * state[start + 2 + i] + 0.5 * force[i];
    }
  return out;
}
const norm2 = (v) => sum(v.map((x) => x * x));
export function stageScore(u, v) {
  return 0.05 * (0.12 * norm2(u) - 0.6 * norm2(v));
}
export function distances(state, target) {
  return [0, 4].map((start) =>
    Math.hypot(state[start] - target[0], state[start + 1] - target[1]),
  );
}
function gaussianPair(rng) {
  const r = Math.sqrt(-2 * Math.log(1 - rng())),
    theta = 2 * Math.PI * rng();
  return [r * Math.cos(theta), r * Math.sin(theta)];
}

export function sampleStart(layout, targets, random) {
  const coord = () => 2 * random() - 1;
  // Condition only on the two public landmarks. Neither the private type nor
  // its draw is an input to the layout sampler.
  while (true) {
    const state = [coord(), coord(), 0, 0, coord(), coord(), 0, 0];
    if (layout === "random") return state;
    const [[a, b], [c, d]] = targets.map((target) => distances(state, target));
    if (layout === "p2" && Math.min(a - b, c - d) >= 0.35) return state;
    if (layout === "p1" && Math.min(b - a, d - c) >= 0.35) return state;
    if (layout === "split" && (Math.max(a, d) < 0.45 || Math.max(b, c) < 0.45))
      return state;
    if (!["p1", "p2", "split"].includes(layout))
      throw new Error("Unknown starting layout");
  }
}

export function newGame(
  model,
  manifest,
  leftPrior,
  layout = "random",
  random = Math.random,
) {
  let state = sampleStart(layout, manifest.targets, random);
  const goal = random() < leftPrior ? 0 : 1;
  const initial = [leftPrior, 1 - leftPrior],
    history = [state];
  let belief = initial,
    hidden = Array(model.tensors["encoder.0.bias"]?.length ?? 0).fill(0);
  let count = 0,
    effort = 0,
    previous = [0, 0, 0, 0],
    result;
  function choose() {
    const remaining = manifest.steps - count;
    return model.gains
      ? treeAction(model, state, belief, remaining, goal, random())
      : actorAction(
          model,
          state,
          previous,
          belief,
          initial,
          remaining / manifest.steps,
          hidden,
          goal,
          gaussianPair(random),
        );
  }
  function view() {
    return {
      state,
      history,
      count,
      initial,
      belief,
      lastCommand: count ? previous.slice(0, 2) : null,
      result,
    };
  }
  return {
    view,
    move(force) {
      if (result) return view();
      if (
        !Array.isArray(force) ||
        force.length !== 2 ||
        !force.every(Number.isFinite)
      )
        throw new Error("Invalid force");
      const v = force.map((x) => clamp(x));
      // P2 has committed v. P1 sees the same pre-step history plus its type.
      const action = choose();
      const u = action.command;
      effort += stageScore(u, v);
      state = advance(state, u, v);
      history.push(state);
      previous = [...u, ...v];
      belief = action.posterior;
      hidden = action.hidden ?? hidden;
      count++;
      if (count === manifest.steps) {
        const [p1, p2] = distances(state, manifest.targets[goal]);
        result = { goal, p1, p2, score: effort + p1 * p1 - p2 * p2 };
      }
      return view();
    },
  };
}

// Full-duration frozen policies. The uninformed player's inputs are public.
export function securityPolicy(weights, state, leftPrior) {
  const dot = (row, x) => x.reduce((a,b,i) => a+b*row[i], 0);
  const context = [...state, 1-leftPrior, 1];
  const center = weights.context.map(row=>dot(row,context));
  return {
    p1(t, kind) {
      return [0,1].map(axis => clamp(center[2*t+axis] +
        (kind-(1-leftPrior))*weights.contrast[t][axis]));
    },
    p2(completed) {
      const past=completed.flat();
      const j=50+past.length;
      return [0,1].map(axis=>clamp(center[j+axis]+dot(weights.gain[past.length+axis],past)));
    }
  };
}

export function pairedGame(weights,manifest,leftPrior,layout,role,random=Math.random) {
  if(!["p1","p2"].includes(role)) throw new Error("Unknown player");
  const informed=role==="p1";
  let state=sampleStart(layout,manifest.targets,random);
  const ai=securityPolicy(weights,state,leftPrior);
  const goal=random()<leftPrior ? 0 : 1;
  const initial=[leftPrior,1-leftPrior], history=[state], past=[];
  let belief=initial, lastCommand=null, effort=0, result;
  function view() {
    const publicInfo={state,history,count:past.length,initial,lastCommand,result};
    return informed ? {...publicInfo,privateGoal:goal} : {...publicInfo,belief};
  }
  function move(force) {
    if(result) return view();
    if(!Array.isArray(force)||force.length!==2||!force.every(Number.isFinite))throw new Error("Invalid force");
    const human=force.map(x=>clamp(x)), t=past.length;
    const v=informed ? ai.p2(past) : human;
    const u=informed ? human : ai.p1(t,goal);
    if(!informed) {
      const other=ai.p1(t,1-goal);
      if(other.some((x,j)=>x!==u[j]))belief=goal?[0,1]:[1,0];
    }
    past.push(u);
    lastCommand=informed?v:u;
    effort+=stageScore(u,v);
    state=advance(state,u,v);
    history.push(state);
    if(past.length===manifest.steps) {
      const [p1,p2]=distances(state,manifest.targets[goal]);
      const cost=effort+p1*p1-p2*p2;
      result={goal,p1,p2,score:informed?-cost:cost};
    }
    return view();
  }
  return {view,move};
}
