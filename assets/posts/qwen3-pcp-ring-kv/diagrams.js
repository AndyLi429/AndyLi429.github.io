(() => {
  const lab = document.querySelector("[data-pcp-lab]");
  if (!lab) return;

  const rankCount = 4;
  const blockCount = 2 * rankCount;
  const pair = (rank) => [rank, blockCount - 1 - rank];
  const block = (index) => "B" + index;
  const kind = (q, k) => k < q ? "full" : k === q ? "causal" : "skip";
  const glyphs = { full: "●", causal: "◩", skip: "·" };
  const meanings = { full: "全看", causal: "块内三角", skip: "跳过" };
  const matrix = lab.querySelector(".pcp-matrix");
  const info = lab.querySelector(".pcp-round-info");
  const colHeaders = [];
  const rowHeaders = [];
  const cells = [];
  let rank = 1;
  let round = 0;

  const header = matrix.createTHead().insertRow();
  const corner = document.createElement("th");
  corner.textContent = "Q↓";
  corner.setAttribute("aria-label", "纵轴 Q，横轴 K/V");
  header.append(corner);
  const body = matrix.createTBody();

  for (let index = 0; index < blockCount; index += 1) {
    const colHeader = document.createElement("th");
    colHeader.scope = "col";
    colHeader.textContent = block(index);
    header.append(colHeader);
    colHeaders.push(colHeader);

    const row = body.insertRow();
    const rowHeader = document.createElement("th");
    rowHeader.scope = "row";
    rowHeader.textContent = block(index);
    row.append(rowHeader);
    rowHeaders.push(rowHeader);

    for (let k = 0; k < blockCount; k += 1) {
      const state = kind(index, k);
      const cell = row.insertCell();
      cell.className = "pcp-" + state;
      cell.textContent = glyphs[state];
      cell.setAttribute("aria-label", meanings[state]);
      cells.push({ cell, q: index, k });
    }
  }

  function describe(q, keys) {
    const used = keys.filter((k) => k <= q);
    const details = used.map((k) => block(k) + " " + meanings[kind(q, k)]);
    return "Q " + block(q) + " · " + (details.join("、") || "跳过");
  }

  function render() {
    const source = (rank - round + rankCount) % rankCount;
    const queries = pair(rank);
    const keys = pair(source);
    rowHeaders.forEach((node, i) => node.classList.toggle("pcp-current-axis", queries.includes(i)));
    colHeaders.forEach((node, i) => node.classList.toggle("pcp-current-axis", keys.includes(i)));
    cells.forEach(({ cell, q, k }) =>
      cell.classList.toggle("pcp-current-cell", queries.includes(q) && keys.includes(k) && k <= q)
    );
    info.textContent =
      "R" + source + " → R" + rank + " · K/V " + keys.map(block).join(" / ") +
      "。 " + queries.map((q) => describe(q, keys)).join("。 ") + "。";
  }

  for (const control of lab.querySelectorAll("[data-control]")) {
    control.addEventListener("click", (event) => {
      const button = event.target.closest("button[data-value]");
      if (!button) return;
      if (control.dataset.control === "rank") rank = Number(button.dataset.value);
      else round = Number(button.dataset.value);
      for (const candidate of control.querySelectorAll("button")) {
        candidate.setAttribute("aria-pressed", String(candidate === button));
      }
      render();
    });
  }

  render();
  lab.hidden = false;
})();
