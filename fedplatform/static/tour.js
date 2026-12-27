// First-visit guide: highlights one part of the page at a time and explains it. Shown once per account in this
// browser, and again from the Guide button. Steps whose target is not on the page are left out.
const Tour = (() => {
  let box, card, steps = [], at = 0, key = null, watch = null, back = null;
  const target = s => s.sel ? document.querySelector(s.sel) : null;

  function place() {
    if (!box) return;
    const el = target(steps[at]), m = 8, vw = document.documentElement.clientWidth, vh = innerHeight;
    if (!el) { Object.assign(box.style, {left: "50%", top: "50%", width: "0px", height: "0px"}); card.style.left = Math.max(12, (vw - card.offsetWidth) / 2) + "px"; card.style.top = Math.max(12, (vh - card.offsetHeight) / 2) + "px"; return; }
    const r = el.getBoundingClientRect();
    Object.assign(box.style, {left: r.left - m + "px", top: r.top - m + "px", width: r.width + 2 * m + "px", height: r.height + 2 * m + "px"});
    const w = card.offsetWidth, h = card.offsetHeight, gap = 18;
    let x = r.left, y;
    if (r.bottom + gap + h < vh) y = r.bottom + gap;                 // below, else above, else beside, else on top of it
    else if (r.top - gap - h > 0) y = r.top - gap - h;
    else if (r.right + gap + w < vw) { x = r.right + gap; y = r.top; }
    else { x = r.right - w - 16; y = vh - h - 16; }
    card.style.left = Math.max(12, Math.min(x, vw - w - 12)) + "px"; card.style.top = Math.max(12, Math.min(y, vh - h - 12)) + "px";
  }
  function show(i) {
    at = i; const s = steps[i], last = i === steps.length - 1, el = target(s);
    if (el) { const r = el.getBoundingClientRect(); if (r.top < 60 || r.bottom > innerHeight - 40) scrollTo({top: scrollY + r.top - (r.height < innerHeight - 320 ? 120 : 20), behavior: "instant"}); }
    card.innerHTML = `<div class="tour-n">${i + 1} of ${steps.length}</div><h2 id="tourT">${s.title}</h2><p id="tourD">${s.text}</p>
      <div class="tour-b"><button class="ghost" data-a="skip">${last ? "Close" : "Skip"}</button><span></span>${i ? '<button class="ghost" data-a="prev">Back</button>' : ""}${last ? "" : '<button data-a="next">Next</button>'}${last && s.action ? `<button data-a="act">${s.action[0]}</button>` : ""}</div>`;
    place(); (card.querySelector('[data-a="act"],[data-a="next"]') || card.querySelector("button")).focus({preventScroll: true});
  }
  function end() {
    if (!box) return;
    if (key) try { localStorage.setItem(key, "1"); } catch (e) { /* private window: the guide simply shows again */ }
    clearInterval(watch); removeEventListener("resize", place); removeEventListener("scroll", place); removeEventListener("keydown", keys, true);
    box.remove(); card.remove(); box = card = null; if (back && back.isConnected) back.focus({preventScroll: true});
  }
  function keys(e) {
    if (e.key === "Escape") end();
    else if (e.key === "ArrowRight" && at < steps.length - 1) show(at + 1);
    else if (e.key === "ArrowLeft" && at) show(at - 1);
    else if (e.key === "Tab") { const b = [...card.querySelectorAll("button")], i = b.indexOf(document.activeElement); b[(i + (e.shiftKey ? -1 : 1) + b.length) % b.length].focus(); }
    else return;
    e.preventDefault(); e.stopPropagation();
  }
  function start(list, storageKey) {
    end(); steps = list.filter(s => !s.sel || target(s)); key = storageKey; back = document.activeElement;
    box = document.createElement("div"); box.className = "tour-box";
    card = document.createElement("div"); card.className = "tour-card"; card.setAttribute("role", "dialog"); card.setAttribute("aria-modal", "true"); card.setAttribute("aria-labelledby", "tourT"); card.setAttribute("aria-describedby", "tourD");
    card.onclick = e => { const a = e.target.dataset.a; if (a === "skip") end(); else if (a === "next") show(at + 1); else if (a === "prev") show(at - 1); else if (a === "act") { const f = steps[at].action[1]; end(); f(); } };
    document.body.append(box, card);
    addEventListener("resize", place); addEventListener("scroll", place, {passive: true}); addEventListener("keydown", keys, true);
    watch = setInterval(place, 400);                                 // the page redraws itself while data comes in
    show(0);
  }
  const seen = k => { try { return !!localStorage.getItem(k); } catch (e) { return false; } };
  const first = (list, k) => { if (!seen(k) && !box) start(list, k); };
  return {start, first, end};
})();
