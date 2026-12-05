"use strict";
// Small SVG helpers shared by the explainer pages (/how, /why). No external libraries; colours come from style.css.
window.Charts = (function () {
  const NS = "http://www.w3.org/2000/svg";
  function el(tag, attrs = {}, text) {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) e.setAttribute(k, v);
    if (text !== undefined) e.textContent = text;
    return e;
  }

  // Horizontal bars, one group per row, one bar per series. viewBox 400 wide so that the text keeps its size on a phone.
  // o: {rows: [{label, values: [..], note, strong, cls: [per-bar class]}], series: [{cls}], max, digits, labelsAbove, labelWidth, fmt(v, j, row), aria}
  function hbar(box, o) {
    const W = 400, ns = o.series.length, bh = o.barH || 12, gap = 3;
    const above = !!o.labelsAbove;
    const lw = above ? 0 : (o.labelWidth || 70);
    const x0 = above ? 0 : lw + 8, x1 = W - (o.valueRoom || 96);
    const barsH = ns * (bh + gap) - gap;
    const rowH = (above ? 19 : 0) + barsH + (o.rowGap || 14);
    const H = o.rows.length * rowH + 4;
    const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": o.aria || "" });
    const sx = (v) => x0 + (x1 - x0) * Math.min(v, o.max) / o.max;
    o.rows.forEach((r, i) => {
      let y = 4 + i * rowH;
      if (above) {
        svg.append(el("text", { class: r.strong ? "sv-bold" : "sv-text", x: 0, y: y + 12 }, r.label));
        y += 19;
      } else {
        svg.append(el("text", { class: r.strong ? "sv-bold" : "sv-text", x: lw, y: y + barsH / 2 + 4, "text-anchor": "end" }, r.label));
      }
      r.values.forEach((v, j) => {
        if (v === null || v === undefined) return;
        const yy = y + j * (bh + gap);
        svg.append(el("rect", { class: (r.cls && r.cls[j]) || o.series[j].cls, x: x0, y: yy, width: Math.max(2, sx(v) - x0), height: bh, rx: 2 }));
        if (o.breakMark && v > o.max) {      // opt-in: bar cut at o.max, drawn with a broken end (the value is written beside)
          const xe = sx(v);
          svg.append(el("path", { class: "sv-cut", d: `M${xe - 9} ${yy + bh + 1} L${xe - 5} ${yy - 1} M${xe - 4} ${yy + bh + 1} L${xe} ${yy - 1}` }));
        }
        const txt = o.fmt ? o.fmt(v, j, r) : `${I18N.num(v, o.digits === undefined ? 3 : o.digits)}%`;
        svg.append(el("text", { class: o.plainValues ? "sv-small" : j === 0 ? "sv-bold" : "sv-small", x: sx(v) + 5, y: yy + bh - 2 }, txt));
      });
    });
    box.replaceChildren(svg);
    return svg;
  }

  return { el, hbar };
})();
