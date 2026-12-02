/* Three small explainers, each labelled "illustration" on its slide.
   (1) hop:  replays the bursts MEASURED by the pipeline in the trace (time vs frequency).
   (2) fft:  a purely conceptual tone and its FFT peak (no numbers: not a measurement).
   (3) cfar: one MEASURED spectrogram row from the trace with its noise floor and CFAR threshold. */
(function () {
  "use strict";
  const T = JSON.parse(document.getElementById("trace-data").textContent);
  const A = T.arrays;
  const C = { bg: "#050505", grid: "#1f1f1f", text: "#a9a49a", amber: "#f5b301", cyan: "#4fc3f7",
              grey: "#777", white: "#f2efe8", red: "#ff6b5e" };

  function ctx(id) {
    const cv = document.getElementById(id);
    if (!cv) return null;
    cv.width = 1400; cv.height = 520;
    return cv.getContext("2d");
  }
  function axes(g, x0, y0, w, h) {
    g.fillStyle = C.bg; g.fillRect(0, 0, 1400, 520);
    g.strokeStyle = C.grid; g.lineWidth = 1;
    for (let k = 0; k <= 10; k++) {
      const x = x0 + w * k / 10; g.beginPath(); g.moveTo(x, y0); g.lineTo(x, y0 + h); g.stroke();
    }
    for (let k = 0; k <= 4; k++) {
      const y = y0 + h * k / 4; g.beginPath(); g.moveTo(x0, y); g.lineTo(x0 + w, y); g.stroke();
    }
    g.font = "20px Consolas, monospace"; g.fillStyle = C.text;
  }

  /* ---------- (1) hopping: measured bursts replayed ---------- */
  const hop = { t: 0, raf: 0 };
  function drawHop() {
    const g = ctx("ix-hop"); if (!g) return;
    const x0 = 90, y0 = 20, w = 1280, h = 440, T1 = T.seconds;
    axes(g, x0, y0, w, h);
    g.fillText("+10 MHz", 4, y0 + 16); g.fillText("0", 60, y0 + h / 2 + 6); g.fillText("-10 MHz", 4, y0 + h);
    g.fillText("0 s", x0, 500); g.fillText(T1 + " s (stream time)", x0 + w - 220, 500);
    for (const [t, f, bw, dur] of A.bursts) {
      if (t > hop.t) continue;
      const x = x0 + w * t / T1, y = y0 + h * (10 - f) / 20;
      const bh = Math.max(3, h * bw / 20), bwid = Math.max(3, w * (dur / 1000) / T1);
      g.fillStyle = f > 2 ? C.cyan : f < -2 ? C.amber : C.grey;
      g.globalAlpha = 0.85; g.fillRect(x, y - bh / 2, bwid, bh); g.globalAlpha = 1;
    }
    g.strokeStyle = C.white; g.beginPath(); g.moveTo(x0 + w * hop.t / T1, y0); g.lineTo(x0 + w * hop.t / T1, y0 + h); g.stroke();
  }
  function playHop() {
    cancelAnimationFrame(hop.raf); hop.t = 0;
    const start = performance.now();
    (function step(now) {
      hop.t = Math.min(T.seconds, (now - start) / 1000 * T.seconds / 8);   // 8 s playback
      drawHop();
      if (hop.t < T.seconds) hop.raf = requestAnimationFrame(step);
    })(start);
  }

  /* ---------- (2) tone and FFT: conceptual ---------- */
  function drawFFT() {
    const g = ctx("ix-fft"); if (!g) return;
    const s = document.getElementById("fft-k"), k = s ? parseFloat(s.value) : 10;
    const N = 128, x0 = 40, w = 1320;
    g.fillStyle = C.bg; g.fillRect(0, 0, 1400, 520);
    g.font = "20px Consolas, monospace"; g.fillStyle = C.text;
    g.fillText("time: the tone's samples (real part)", x0, 26);
    g.fillText("frequency: FFT power (Hann window)", x0, 286);
    g.strokeStyle = C.cyan; g.lineWidth = 3; g.beginPath();
    for (let n = 0; n < N; n++) {
      const x = x0 + w * n / (N - 1), y = 140 - 90 * Math.cos(2 * Math.PI * k * n / N);
      n ? g.lineTo(x, y) : g.moveTo(x, y);
    }
    g.stroke();
    const P = [];
    for (let m = 0; m < N; m++) {
      let re = 0, im = 0;
      for (let n = 0; n < N; n++) {
        const win = 0.5 - 0.5 * Math.cos(2 * Math.PI * n / (N - 1));
        const ph = 2 * Math.PI * (k - (m - N / 2)) * n / N;
        re += win * Math.cos(ph); im += win * Math.sin(ph);
      }
      P.push(10 * Math.log10((re * re + im * im) / Math.pow(N / 2, 2) + 1e-6));
    }
    const bw = w / N;
    for (let m = 0; m < N; m++) {
      const v = Math.max(0, (P[m] + 60) / 60), bh = 200 * v;
      g.fillStyle = v > 0.9 ? C.amber : "#3a3a3a";
      g.fillRect(x0 + m * bw + 1, 500 - bh, bw - 2, bh);
    }
    g.fillStyle = C.text; g.fillText("low", x0, 518); g.fillText("high", x0 + w - 50, 518);
  }

  /* ---------- (3) CFAR on a measured row ---------- */
  function drawCFAR() {
    const g = ctx("ix-cfar"); if (!g) return;
    const R = A.cfar_row, s = document.getElementById("cfar-off"), off = s ? parseFloat(s.value) : 0;
    const out = document.getElementById("cfar-off-v"); if (out) out.textContent = (off > 0 ? "+" : "") + off + " dB";
    const x0 = 90, y0 = 20, w = 1280, h = 400, lo = -60, hi = 10, n = R.power_db.length;
    axes(g, x0, y0, w, h);
    const Y = (v) => y0 + h * (hi - Math.max(lo, Math.min(hi, v))) / (hi - lo);
    const X = (j) => x0 + w * j / (n - 1);
    g.fillText(hi + " dB", 10, y0 + 16); g.fillText(lo + " dB", 10, y0 + h);
    g.fillText("-10 MHz", x0, 450); g.fillText("+10 MHz", x0 + w - 100, 450);
    function line(arr, color, lw, add) {
      g.strokeStyle = color; g.lineWidth = lw; g.beginPath();
      arr.forEach((v, j) => { const y = Y(v + (add || 0)); j ? g.lineTo(X(j), y) : g.moveTo(X(j), y); });
      g.stroke();
    }
    line(R.power_db, C.white, 2);
    line(R.noise_floor_db, C.grey, 3);
    line(R.threshold_db, C.amber, 3, off);
    let count = 0;
    R.power_db.forEach((v, j) => {
      if (v > R.threshold_db[j] + off) { count++; g.fillStyle = C.cyan; g.fillRect(X(j) - 2, 466, 5, 16); }
      if (R.detected[j]) { g.fillStyle = C.red; g.fillRect(X(j) - 2, 490, 5, 16); }
    });
    g.fillStyle = C.cyan; g.fillText("above the line: " + count + " of " + n + " points", x0 + 380, 450);
  }

  function wire() {
    const b = document.getElementById("hop-play"); if (b) b.onclick = playHop;
    const f = document.getElementById("fft-k"); if (f) f.oninput = drawFFT;
    const c = document.getElementById("cfar-off"); if (c) c.oninput = drawCFAR;
    hop.t = T.seconds; drawHop(); drawFFT(); drawCFAR();
  }
  document.addEventListener("slidechange", (e) => {
    if (e.detail.slide.querySelector("#ix-hop")) playHop();
  });
  wire();
})();
