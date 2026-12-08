const buttons = [...document.querySelectorAll("[data-prior]")];
const layout = document.getElementById("case-layout");
const params = new URLSearchParams(location.search);
let prior = params.get("prior") || "0.5";
if (!buttons.some((b) => b.dataset.prior === prior)) prior = "0.5";
if ([...layout.options].some((o) => o.value === params.get("layout")))
  layout.value = params.get("layout");

function show(entries) {
  for (const b of buttons)
    b.setAttribute("aria-pressed", String(b.dataset.prior === prior));
  const pair = entries
    .filter((e) => e.layout === layout.value && e.prior === Number(prior))
    .sort((a, b) => a.goal - b.goal);
  const figures = pair.map((e) => {
    const goal = e.goal ? "right" : "left";
    const fig = document.createElement("figure"),
      img = document.createElement("img"),
      caption = document.createElement("figcaption");
    img.alt = `True goal on the ${goal}, ${100 * e.prior}% prior on the left. P1 and P2 trajectories and the public posterior.`;
    img.src = `./assets/replays/${e.scenario}.gif?v=3`;
    img.width = 650;
    img.height = 442;
    const [a, b] = e.distances.map((d) => d[e.goal].toFixed(2));
    caption.textContent = `${e.sample === "test" ? "Test scenario" : "Additional rollout"} ${e.scenario}. Starting distance to the ${goal} goal was ${a} for P1 and ${b} for P2.`;
    fig.append(img, caption);
    return fig;
  });
  document.getElementById("cases").replaceChildren(...figures);
  document.getElementById("sample").textContent = pair.some(
    (e) => e.sample === "illustration",
  )
    ? "The right-goal example uses an additional seeded rollout. This combination did not occur in the 100-scenario test split."
    : "Both examples come from the 100-scenario test split. Positions vary between the two episodes.";
  const query = new URLSearchParams({ prior, layout: layout.value });
  document.getElementById("play-case").href = `./?${query}`;
  history.replaceState(null, "", `?${query}`);
}
try {
  const response = await fetch("./assets/replay-cases.json");
  if (!response.ok) throw new Error("case index unavailable");
  const entries = await response.json();
  for (const b of buttons)
    b.addEventListener("click", () => {
      prior = b.dataset.prior;
      show(entries);
    });
  layout.addEventListener("change", () => show(entries));
  show(entries);
  layout.disabled = false;
  for (const button of buttons) button.disabled = false;
} catch {
  document.getElementById("sample").textContent =
    "The replay index could not load. Use the scenario link below to view the clips.";
}
