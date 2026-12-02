/* MAG_NULL deck runtime: navigation, scaling, notes, overview, fullscreen, swipe. No dependencies. */
(function () {
  "use strict";
  const deck = document.getElementById("deck");
  const slides = Array.from(deck.querySelectorAll(".slide"));
  const notes = document.getElementById("notes");
  const bar = document.getElementById("progress");
  const num = document.getElementById("num");
  let i = 0;

  function fit() {
    if (document.body.classList.contains("overview")) return;
    const s = Math.min(window.innerWidth / 1600, window.innerHeight / 900);
    deck.style.transform = "scale(" + s + ")";
  }

  function show(n) {
    i = Math.max(0, Math.min(slides.length - 1, n));
    slides.forEach((el, k) => el.classList.toggle("active", k === i));
    bar.style.width = ((i + 1) / slides.length * 100) + "%";
    num.textContent = (i + 1) + " / " + slides.length;
    const n0 = slides[i].querySelector(".notes");
    const title = slides[i].dataset.title || "";
    notes.innerHTML = "<h4>Speaker notes · " + (i + 1) + " · " + title + "</h4>" + (n0 ? n0.innerHTML : "<p>(none)</p>");
    if (location.hash !== "#" + (i + 1)) history.replaceState(null, "", "#" + (i + 1));
    document.dispatchEvent(new CustomEvent("slidechange", { detail: { index: i, slide: slides[i] } }));
  }

  function overview(on) {
    document.body.classList.toggle("overview", on);
    if (on) { deck.style.transform = "none"; slides[i].scrollIntoView({ block: "center" }); } else fit();
  }

  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT") return;
    const k = e.key;
    if (["ArrowRight", "ArrowDown", "PageDown", " "].includes(k)) { e.preventDefault(); show(i + 1); }
    else if (["ArrowLeft", "ArrowUp", "PageUp", "Backspace"].includes(k)) { e.preventDefault(); show(i - 1); }
    else if (k === "Home") show(0);
    else if (k === "End") show(slides.length - 1);
    else if (k === "n" || k === "N") notes.classList.toggle("on");
    else if (k === "o" || k === "O" || (k === "Escape" && document.body.classList.contains("overview")))
      overview(!document.body.classList.contains("overview"));
    else if (k === "f" || k === "F") {
      if (document.fullscreenElement) document.exitFullscreen();
      else if (document.documentElement.requestFullscreen) document.documentElement.requestFullscreen();
    }
  });

  slides.forEach((el, k) => el.addEventListener("click", () => {
    if (document.body.classList.contains("overview")) { overview(false); show(k); }
  }));

  let x0 = null, y0 = null;
  document.addEventListener("touchstart", (e) => { x0 = e.touches[0].clientX; y0 = e.touches[0].clientY; }, { passive: true });
  document.addEventListener("touchend", (e) => {
    if (x0 === null) return;
    const dx = e.changedTouches[0].clientX - x0, dy = e.changedTouches[0].clientY - y0;
    if (Math.abs(dx) > 50 && Math.abs(dx) > Math.abs(dy) && e.target.tagName !== "INPUT") show(i + (dx < 0 ? 1 : -1));
    x0 = null;
  }, { passive: true });

  window.addEventListener("resize", fit);
  window.addEventListener("beforeprint", () => slides.forEach((el) => el.classList.add("active")));
  window.addEventListener("afterprint", () => show(i));
  fit();
  show((parseInt(location.hash.slice(1), 10) || 1) - 1);
})();
