(() => {
  "use strict";

  for (const tabs of document.querySelectorAll("sakuga-tabs")) {
    const lastIndex = tabs.querySelectorAll("option").length - 1;
    const updateEdge = (index) => tabs.toggleAttribute("data-last-selected", index === lastIndex);
    updateEdge(tabs.selected);
    tabs.addEventListener("change", (event) => updateEdge(event.detail.index));
  }
})();