(() => {
  "use strict";
  const { movies, starters, popular, neighbors } = window.CUTLIST_DATA;
  // Match the Sakuga canvas's CSS box to the dimensions its renderer uses.
  function syncEffectsViewport() {
    document.documentElement.style.setProperty("--cutlist-fx-width", window.innerWidth + "px");
    document.documentElement.style.setProperty("--cutlist-fx-height", window.innerHeight + "px");
  }
  syncEffectsViewport();
  window.addEventListener("resize", syncEffectsViewport);
  window.visualViewport?.addEventListener("resize", syncEffectsViewport);

  const liked = new Set();
  const watched = new Set();
  const byId = (id) => document.getElementById(id);
  const el = (tag, className, value) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (value) node.textContent = value;
    return node;
  };
  const PAGE_SIZE = 12;
  const apiBase = window.CUTLIST_API_URL || "";
  let pendingRecommendation;
  const recommendButton = byId("recommend");
  const recommendationStatus = byId("recommendation-status");
  let genre = "All";
  let searchMode = "title";
  const activeSearchField = () => byId(searchMode === "title" ? "title-search" : "description-search");
  let limit = PAGE_SIZE;
  let searchTimer;
  let searchRequest;
  const SEARCH_CACHE_KEY = "cutlist-search-v2:" + apiBase;
  const SEARCH_CACHE_LIMIT = 24;
  const searchCache = new Map();
  let latestSearch;
  try {
    const entries = JSON.parse(sessionStorage.getItem(SEARCH_CACHE_KEY) || "[]");
    for (const [key, picks] of entries.slice(-SEARCH_CACHE_LIMIT)) {
      if (typeof key === "string" && Array.isArray(picks)) searchCache.set(key, picks);
    }
  } catch {
    // Private browsing or a storage limit can leave only the in-memory cache.
  }

  function rememberSearch(key, picks) {
    searchCache.delete(key);
    searchCache.set(key, picks);
    if (searchCache.size > SEARCH_CACHE_LIMIT) {
      searchCache.delete(searchCache.keys().next().value);
    }
    try {
      sessionStorage.setItem(SEARCH_CACHE_KEY, JSON.stringify([...searchCache]));
    } catch {
      // The in-memory cache still works for this page.
    }
  }

  function renderCatalogueResults(picks, mode) {
    for (const pick of picks) {
      movies[pick.movie_id] ??= {
        title: pick.title, year: pick.release_year, genres: pick.genres, poster: pick.poster_path,
      };
    }
    byId("cards").replaceChildren(...picks.slice(0, limit).map((pick) => movieCard(pick.movie_id)));
    byId("search-status").textContent = picks.length
      ? "Showing " + Math.min(limit, picks.length) + (mode === "title" ? " title matches" : " semantic matches")
      : mode === "title" ? "No matches. Try another title or year." : "No matches for this genre.";
    byId("show-more").hidden = picks.length <= limit;
  }

  async function searchCatalogue(query, key, mode) {
    const controller = new AbortController();
    searchRequest = controller;
    const timeout = setTimeout(() => controller.abort("timeout"), 75000);
    const params = new URLSearchParams({ q: query.slice(0, mode === "title" ? 200 : 500), limit: "48" });
    if (genre !== "All") params.set("genre", genre);
    try {
      const response = await fetch(apiBase + (mode === "title" ? "/movies/search?" : "/movies/semantic?") + params, { signal: controller.signal });
      if (!response.ok) throw new Error("Catalogue search unavailable.");
      const { movies: picks, source } = await response.json();
      if (controller.signal.aborted) return;
      latestSearch = { key, picks };
      if (mode === "title" || source === "qdrant") rememberSearch(key, picks);
      renderCatalogueResults(picks, mode);
    } catch {
      if (!controller.signal.aborted || controller.signal.reason === "timeout") {
        filterMovies(true);
      }
    } finally {
      clearTimeout(timeout);
    }
  }

  function clearResults() {
    pendingRecommendation?.abort();
    byId("results").hidden = true;
  }

  function updateQueue() {
    byId("likes-count").textContent = liked.size;
    byId("seen-count").textContent = watched.size;
    byId("reset").disabled = watched.size === 0;
    byId("recommend").textContent = liked.size ? "Get recommendations" : "See popular movies";
    byId("queue-tip").textContent = liked.size
      ? "Liked movies guide the list. Watched movies are hidden."
      : "Add 3–5 likes for a better starting point, or see what’s popular.";

    const entries = [...watched].reverse().map((id) => {
      const row = el("li");
      const title = el("span", "", movies[id].title);
      const button = el("button", "", "×");
      button.type = "button";
      button.setAttribute("aria-label", "Remove " + movies[id].title + " from your picks");
      button.addEventListener("click", () => {
        liked.delete(id);
        watched.delete(id);
        clearResults();
        updateQueue();
        syncCards();
        const movieControl = byId("cards").querySelector('[data-id="' + id + '"] sakuga-checkbox');
        const focusTarget = movieControl?.shadowRoot?.querySelector("input") || activeSearchField();
        focusTarget.focus();
      });
      row.append(title, button);
      return row;
    });
    byId("selection-list").replaceChildren(...entries);
  }

  function syncCards() {
    for (const card of byId("cards").children) {
      const id = Number(card.dataset.id);
      card.dataset.liked = liked.has(id);
      card.querySelector(".like").checked = liked.has(id);
      card.querySelector(".seen").checked = watched.has(id);
    }
  }

  function movieCard(id, controls = true, movie = movies[id]) {
    const card = el("article", "card");
    card.dataset.id = id;
    const poster = el("div", "poster");
    poster.setAttribute("aria-hidden", "true");
    if (movie.poster) {
      const img = el("img");
      img.alt = "";
      img.width = 342;
      img.height = 513;
      img.loading = "lazy";
      img.decoding = "async";
      img.addEventListener("error", () => img.remove(), { once: true });
      img.src = "https://image.tmdb.org/t/p/w342" + movie.poster;
      poster.append(img);
    }
    const body = el("div", "card-body");
    body.append(el("h3", "", movie.title), el("p", "", [movie.year, ...movie.genres.slice(0, 2)].filter(Boolean).join(" · ")));
    if (controls) {
      const group = el("div", "card-controls");
      const like = el("sakuga-checkbox", "like", "I liked this");
      const seen = el("sakuga-checkbox", "seen", "Already watched");
      card.dataset.liked = liked.has(id);
      if (liked.has(id)) like.setAttribute("checked", "");
      if (watched.has(id)) seen.setAttribute("checked", "");
      like.addEventListener("change", () => {
        if (like.checked) { liked.add(id); watched.add(id); }
        else liked.delete(id);
        clearResults();
        updateQueue();
        syncCards();
      });
      seen.addEventListener("change", () => {
        if (seen.checked) watched.add(id);
        else { watched.delete(id); liked.delete(id); }
        clearResults();
        updateQueue();
        syncCards();
      });
      group.append(like, seen);
      body.append(group);
    }
    card.append(poster, body);
    return card;
  }

  const commonWords = new Set(
    "a an and are as at about be by for from has he her his in into is it its of on or she so than that the their them they this to was were where which who will with you".split(" ")
  );
  const words = (text) => (
    (text.toLocaleLowerCase().match(/[\p{L}\p{N}]+/gu) || [])
      .filter((word) => word.length > 1 && !commonWords.has(word))
  );
  const descriptions = window.CUTLIST_DESCRIPTIONS;
  const descriptionWords = new Map(starters.map((id) => [
    id, new Set(words([descriptions[id] || "", ...movies[id].genres].join(" "))),
  ]));
  const frequency = new Map();
  for (const tokens of descriptionWords.values()) {
    for (const token of tokens) frequency.set(token, (frequency.get(token) || 0) + 1);
  }

  function filterMovies(localFallback = false) {
    clearTimeout(searchTimer);
    searchRequest?.abort();
    const query = activeSearchField().value.trim();
    if (!localFallback && query.length >= (searchMode === "title" ? 1 : 3)) {
      const mode = searchMode;
      const key = JSON.stringify([mode, query, genre]);
      if (searchCache.has(key)) {
        const picks = searchCache.get(key);
        rememberSearch(key, picks);
        renderCatalogueResults(picks, mode);
        return;
      }
      if (latestSearch?.key === key) {
        renderCatalogueResults(latestSearch.picks, mode);
        return;
      }
      byId("search-status").textContent = mode === "title" ? "Searching the full catalogue…" : "Searching movie descriptions…";
      byId("show-more").hidden = true;
      searchTimer = setTimeout(() => searchCatalogue(query, key, mode), 400);
      return;
    }
    const terms = query.toLocaleLowerCase().split(/\s+/).filter(Boolean);
    const eligible = starters.filter((id) => genre === "All" || movies[id].genres.includes(genre));
    let matched;

    if (searchMode === "description" && query) {
      const keywords = [...new Set(words(query))];
      matched = eligible
        .map((id) => {
          const tokens = descriptionWords.get(id);
          const score = keywords.reduce((sum, term) => (
            sum + (tokens.has(term) ? Math.log1p(starters.length / frequency.get(term)) : 0)
          ), 0);
          return [id, score];
        })
        .filter(([, score]) => score > 0)
        .sort((a, b) => b[1] - a[1])
        .map(([id]) => id);
    } else {
      matched = eligible.filter((id) => {
        const m = movies[id];
        return terms.every((term) => (m.title + " " + (m.year || "")).toLocaleLowerCase().includes(term));
      });
    }

    byId("cards").replaceChildren(...matched.slice(0, limit).map((id) => movieCard(id)));
    byId("search-status").textContent = matched.length
      ? "Showing " + Math.min(limit, matched.length) + " of " + matched.length + " movies"
      : searchMode === "description"
        ? "No matches. Try a different plot detail or genre."
        : "No matches. Try another title or genre.";
    if (localFallback) {
      byId("search-status").textContent += searchMode === "title"
        ? " Full catalogue unavailable. Showing starter movies."
        : " Showing keyword results while semantic search is unavailable.";
    }
    byId("show-more").hidden = matched.length <= limit;
  }

  function localRecommendations() {
    const scores = new Map();
    for (const id of liked) {
      for (const [candidate, score] of neighbors[id] || []) {
        if (!watched.has(candidate)) scores.set(candidate, (scores.get(candidate) || 0) + score);
      }
    }
    const ranked = [...scores].sort((a,b) => b[1] - a[1] || a[0] - b[0]).map(([id]) => id);
    const result = [...new Set([...ranked, ...popular.filter((id) => !watched.has(id))])].slice(0, 20);
    return {
      personalized: scores.size > 0,
      cards: result.map((id) => movieCard(id, false)),
    };
  }

  async function recommendations() {
    if (pendingRecommendation) return;
    const controller = new AbortController();
    pendingRecommendation = controller;
    recommendButton.disabled = true;
    recommendationStatus.textContent = "Finding movies…";
    const timeout = setTimeout(() => controller.abort("timeout"), 75000);

    try {
      let result;
      let note;
      try {
        const response = await fetch(apiBase + "/recommendations", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            liked_movie_ids: [...liked],
            watched_movie_ids: [...watched],
            top_k: 20,
          }),
          signal: controller.signal,
        });
        if (!response.ok) throw new Error("Recommendation API unavailable.");
        const { recommendations: picks, mode } = await response.json();
        result = {
          personalized: mode !== "popularity",
          cards: picks.map((pick) => movieCard(pick.movie_id, false, {
            title: pick.title,
            year: pick.release_year,
            genres: pick.genres,
            poster: pick.poster_path,
          })),
        };
        note = {
          weighted_rrf: "Ranked by WALS and Two-Tower using your likes.",
          wals: "Ranked by WALS using your likes.",
          two_tower: "Ranked by Two-Tower using your likes.",
          popularity: "Popular picks from MovieLens.",
        }[mode];
      } catch {
        if (controller.signal.aborted && controller.signal.reason !== "timeout") return;
        result = localRecommendations();
        note = result.personalized
          ? "The recommendation service is unavailable. Showing picks from the local Item-CF model."
          : "The recommendation service is unavailable. Showing local popular picks.";
      }
      if (controller.signal.aborted && controller.signal.reason !== "timeout") return;
      byId("results-title").textContent = result.personalized ? "Your next picks." : "Popular movies.";
      byId("results-note").textContent = note;
      byId("result-cards").replaceChildren(...result.cards);
      byId("results").hidden = false;
      byId("results-title").focus({ preventScroll: true });
      byId("results").scrollIntoView({ block: "start", behavior: "instant" });
      recommendButton.done?.();
    } finally {
      clearTimeout(timeout);
      pendingRecommendation = undefined;
      recommendButton.disabled = false;
      recommendationStatus.textContent = "";
    }
  }

  const genreTabs = byId("genres");
  const genrePanel = byId("genre-panel");
  genreTabs.addEventListener("change", (event) => {
    genre = event.detail.value;
    limit = PAGE_SIZE;
    genrePanel.setAttribute("aria-label", genre + " movies");
    filterMovies();
  });

  byId("catalogue-count").textContent = starters.length + " starter movies";
  function refreshSearch() {
    limit = PAGE_SIZE;
    filterMovies();
  }

  byId("search-mode").addEventListener("change", (event) => {
    searchMode = event.detail.value;
    byId("title-panel").hidden = searchMode !== "title";
    byId("description-panel").hidden = searchMode !== "description";
    refreshSearch();
  });

  for (const field of [byId("title-search"), byId("description-search")]) {
    field.addEventListener("input", refreshSearch);
    field.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && field.value) {
        event.preventDefault();
        field.value = "";
        refreshSearch();
      }
    });
  }

  for (const form of [byId("movie-search"), byId("description-form")]) {
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      refreshSearch();
    });
  }

  byId("show-more").addEventListener("click", () => { limit += PAGE_SIZE; filterMovies(); });
  byId("reset").addEventListener("click", () => {
    liked.clear();
    watched.clear();
    clearResults();
    updateQueue();
    syncCards();
    activeSearchField().focus();
  });
  const modelHelp = byId("model-help");
  let tooltipWasOpen = false;

  modelHelp.addEventListener("pointerdown", () => {
    tooltipWasOpen = modelHelp.open;
  });
  modelHelp.addEventListener("click", (event) => {
    // Give touch visitors a chance to read the hint before navigating.
    if (event.pointerType === "touch" && !tooltipWasOpen) return;
    window.location.assign(modelHelp.dataset.href);
  });

  byId("recommend").addEventListener("click", recommendations);
  filterMovies();
  updateQueue();
})();