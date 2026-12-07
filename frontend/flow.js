(() => {
  "use strict";
  const byId = (id) => document.getElementById(id);
  const nodeIds = ["request-node", "wals-node", "tower-node", "fallback-node", "merge-node", "output-node"];
  const scenarios = {
    normal: {
      steps: [
        [["request-node"], "The browser sends your liked and watched movie IDs."],
        [["wals-node", "tower-node"], "Both channels retrieve up to 100 unseen candidates independently."],
        [["merge-node"], "Weighted RRF merges candidates using 75% WALS and 25% Two-Tower."],
        [["output-node"], "Return up to 20 movies, excluding your liked and watched titles."],
      ],
      rank: ["Weighted rank fusion", "Combine the two lists by rank. Movies that rank high in both lists get credit from both channels."],
    },
    empty: {
      steps: [
        [["request-node"], "The request has no usable liked movies."],
        [["fallback-node"], "Popularity provides the ranking because there is no taste history to personalize from."],
        [["output-node"], "Return up to 20 popular movies you have not marked as watched."],
      ],
      fallback: ["Popularity", "Rank movies by how many positive training ratings each received.", "Filter out watched movies"],
      rank: ["No rank fusion needed", "The Popularity list already has an order."],
    },
    partial: {
      steps: [
        [["request-node"], "The API is up, but WALS could not load its movie factors or failed to score this request."],
        [["tower-node"], "Two-Tower still uses the likes to retrieve unseen movies."],
        [["merge-node"], "Use the available Two-Tower ranking directly."],
        [["output-node"], "Return up to 20 movies, excluding your liked and watched titles."],
      ],
      rank: ["Use the available ranking", "With WALS unavailable, the remaining Two-Tower candidates keep their original rank."],
    },
    offline: {
      steps: [
        [["request-node"], "The API is offline or still starting."],
        [["fallback-node"], "The browser uses its saved Item-CF neighbors. With no usable likes, it uses Popularity."],
        [["output-node"], "The browser returns up to 20 results without waiting for the model API."],
      ],
      fallback: ["Local Item-CF", "Sum neighbor scores from movies you liked. If there are no usable likes, use the saved Popularity list.", "Runs in the browser"],
      rank: ["No server ranking needed", "The browser already has the fallback ranking."],
    },
  };
  let name = "normal";
  let step = 0;

  function render() {
    const scenario = scenarios[name];
    const [current, message] = scenario.steps[step];
    const fallback = byId("fallback-node");
    byId("two-tower").hidden = name !== "normal" && name !== "partial";
    byId("wals-node").hidden = Boolean(scenario.fallback);
    byId("tower-node").hidden = Boolean(scenario.fallback);
    const wals = byId("wals-node");
    wals.dataset.unavailable = String(name === "partial");
    wals.querySelector("p:not(.flow-tag)").textContent = name === "partial"
      ? "For example, the WALS factor file is missing or the scoring step errors. Two-Tower can still answer if it is healthy."
      : "Use the liked movie IDs to solve for a temporary 64-dimensional taste vector against fixed movie factors.";
    byId("wals-node").querySelector(".flow-node-foot").textContent = name === "partial"
      ? "Unavailable for this request"
      : "Dot product → top 100 unseen movies";
    fallback.hidden = !scenario.fallback;
    if (scenario.fallback) {
      ["fallback-title", "fallback-body", "fallback-foot"].forEach(
        (id, i) => { byId(id).textContent = scenario.fallback[i]; }
      );
    }
    byId("merge-node").hidden = Boolean(scenario.fallback);
    byId("merge-node").previousElementSibling.hidden = Boolean(scenario.fallback);
    byId("merge-title").textContent = scenario.rank[0];
    byId("merge-body").textContent = scenario.rank[1];
    byId("flow-weights").hidden = name !== "normal";
    byId("output-body").textContent = name === "empty"
      ? "Return the highest-ranked popular movies that aren’t in your watched list."
      : "Return the highest-ranked movies with liked and watched titles removed.";
    for (const id of nodeIds) {
      const el = byId(id);
      const active = current.includes(id);
      el.dataset.current = String(active);
      if (active) el.setAttribute("aria-current", "step");
      else el.removeAttribute("aria-current");
    }
    byId("flow-status").textContent = "Step " + (step + 1) + " of " + scenario.steps.length + " · " + message;
    byId("flow-next").textContent = step + 1 === scenario.steps.length ? "Replay route" : "Next step";
  }

  byId("back-to-picker").addEventListener("click", () => {
    window.location.assign("index.html#picker");
  });

  byId("scenario").addEventListener("change", (event) => {
    name = event.detail.value;
    step = 0;
    byId("scenario-panel").setAttribute("aria-label", event.detail.label);
    render();
  });
  byId("flow-next").addEventListener("click", () => {
    step = (step + 1) % scenarios[name].steps.length;
    render();
  });
  render();
})();
