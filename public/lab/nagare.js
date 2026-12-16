// フローマッチングのおもちゃ：行動 a=(横, 前) が「左から回る」「右から回る」の 2 つの山に分かれる場面。
// データが混合ガウス Σ π_k N(μ_k, s²I) なら、x_τ = τ ε + (1−τ) a（τ=1 が雑音、SmolVLA の実装の向き）の
// 最適な速度場 v*(x, τ) = E[ε − a | x_τ = x] は式で書ける：v* = (x − E[a | x_τ = x]) / τ。
(() => {
  const cv = document.getElementById('fm-cv');
  if (!cv) return;
  const ctx = cv.getContext('2d');
  const W = 720, H = 430;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  cv.width = W * dpr; cv.height = H * dpr; ctx.scale(dpr, dpr);
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const X0 = -3.4, X1 = 3.4, Y0 = -2.4, Y1 = 2.9;
  const px = (x) => (x - X0) / (X1 - X0) * W;
  const py = (y) => H - (y - Y0) / (Y1 - Y0) * H;
  const OB = { x: 0, y: 1.6, r: 0.55 };
  const st = { steps: 10, pL: 0.5, s: 0.18, field: false, k: null, anim: 0 };
  let parts = [], trails = [];

  // 乱数（再現できるように）
  let seed = 7;
  const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
  const gauss = () => { const u = Math.max(1e-9, rnd()), v = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); };

  const modes = () => [{ m: [-1.3, 1.6], p: st.pL }, { m: [1.3, 1.6], p: 1 - st.pL }];
  function vel(x, y, t) {
    const s2 = st.s * st.s, a = 1 - t, sig2 = a * a * s2 + t * t, c = a * s2 / sig2;
    let wsum = 0, ex = 0, ey = 0;
    const ms = modes();
    const lw = ms.map(({ m, p }) => (p > 0 ? Math.log(p) : -1e9) - ((x - a * m[0]) ** 2 + (y - a * m[1]) ** 2) / (2 * sig2));
    const mx = Math.max(...lw);
    ms.forEach(({ m }, i) => {
      const w = Math.exp(lw[i] - mx);
      wsum += w;
      ex += w * (m[0] + c * (x - a * m[0]));
      ey += w * (m[1] + c * (y - a * m[1]));
    });
    ex /= wsum; ey /= wsum;
    return [(x - ex) / t, (y - ey) / t];
  }
  function run() {
    seed = 7;
    parts = Array.from({ length: 400 }, () => [gauss(), gauss()]);
    trails = parts.map((p) => [p.slice()]);
    const n = st.steps, dt = -1 / n;
    for (let k = 0; k < n; k++) {
      const t = 1 + k * dt;
      parts = parts.map(([x, y], i) => {
        const [vx, vy] = vel(x, y, t);
        const q = [x + dt * vx, y + dt * vy];
        trails[i].push(q);
        return q;
      });
    }
  }
  function draw(prog) {
    const ink = css('--ink'), shu = css('--shu'), ai = css('--ai'), muted = css('--muted'), rule = css('--rule');
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = css('--paper2'); ctx.fillRect(0, 0, W, H);
    // 障害物
    ctx.beginPath(); ctx.arc(px(OB.x), py(OB.y), OB.r / (X1 - X0) * W, 0, 7);
    ctx.fillStyle = muted; ctx.globalAlpha = .35; ctx.fill(); ctx.globalAlpha = 1;
    ctx.strokeStyle = ink; ctx.lineWidth = 1.2; ctx.stroke();
    ctx.fillStyle = ink; ctx.font = '12px ' + css('--sans'); ctx.textAlign = 'center';
    ctx.fillText('障害物', px(OB.x), py(OB.y + OB.r) - 6);
    // お手本（データ）の山
    const ms = modes();
    ms.forEach(({ m, p }) => {
      if (p <= 0) return;
      ctx.beginPath(); ctx.arc(px(m[0]), py(m[1]), 2 * st.s / (X1 - X0) * W, 0, 7);
      ctx.strokeStyle = ai; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.2; ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = ai; ctx.font = '11.5px ' + css('--sans');
      ctx.fillText(`お手本 ${Math.round(p * 100)}%`, px(m[0]), py(m[1] + 2 * st.s) - 6);
    });
    // 出発点の雑音の広がり（標準正規の 2σ）
    ctx.beginPath(); ctx.arc(px(0), py(0), 2 / (X1 - X0) * W, 0, 7);
    ctx.strokeStyle = muted; ctx.setLineDash([2, 4]); ctx.lineWidth = 1; ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = muted; ctx.font = '11.5px ' + css('--sans');
    ctx.fillText('雑音（τ=1）の広がり', px(0), py(-2) + 16);
    // 速度場
    const n = st.steps;
    const kshow = Math.min(n - 1, Math.floor(prog * n));
    if (st.field) {
      const t = 1 - kshow / n;
      ctx.strokeStyle = rule; ctx.lineWidth = 1;
      for (let gx = -3; gx <= 3.01; gx += 0.4) for (let gy = -2; gy <= 2.6; gy += 0.4) {
        const [vx, vy] = vel(gx, gy, t);
        const L = Math.hypot(vx, vy) || 1, sc = 0.16 / L * Math.min(1, L);
        ctx.beginPath(); ctx.moveTo(px(gx), py(gy)); ctx.lineTo(px(gx - vx * sc), py(gy - vy * sc)); ctx.stroke();
      }
    }
    // 道すじ
    const upto = prog * n;
    ctx.lineWidth = 1;
    trails.forEach((tr) => {
      ctx.beginPath();
      ctx.moveTo(px(tr[0][0]), py(tr[0][1]));
      const kk = Math.floor(upto);
      for (let k = 1; k <= kk; k++) ctx.lineTo(px(tr[k][0]), py(tr[k][1]));
      if (kk < n) {
        const f = upto - kk, a = tr[kk], b = tr[kk + 1];
        ctx.lineTo(px(a[0] + (b[0] - a[0]) * f), py(a[1] + (b[1] - a[1]) * f));
      }
      ctx.strokeStyle = shu; ctx.globalAlpha = .13; ctx.stroke(); ctx.globalAlpha = 1;
    });
    trails.forEach((tr) => {
      const kk = Math.min(n, Math.floor(upto));
      let p = tr[kk];
      if (kk < n) { const f = upto - kk, b = tr[kk + 1]; p = [p[0] + (b[0] - p[0]) * f, p[1] + (b[1] - p[1]) * f]; }
      ctx.fillStyle = shu; ctx.fillRect(px(p[0]) - 1.5, py(p[1]) - 1.5, 3, 3);
    });
    // 回帰の答え（平均）
    const mx = ms.reduce((s, { m, p }) => s + p * m[0], 0), my = ms.reduce((s, { m, p }) => s + p * m[1], 0);
    ctx.strokeStyle = ink; ctx.lineWidth = 2.2;
    const cx = px(mx), cy = py(my);
    ctx.beginPath(); ctx.moveTo(cx - 7, cy - 7); ctx.lineTo(cx + 7, cy + 7); ctx.moveTo(cx + 7, cy - 7); ctx.lineTo(cx - 7, cy + 7); ctx.stroke();
    ctx.fillStyle = ink; ctx.font = '700 12px ' + css('--sans'); ctx.textAlign = 'center';
    ctx.fillText('✕ 回帰の答え（平均）', cx, py(OB.y - OB.r) + 16);
    if (prog >= 1) readout();
  }
  function readout() {
    let L = 0, R = 0, ob = 0;
    parts.forEach(([x, y]) => {
      if (Math.hypot(x - OB.x, y - OB.y) < OB.r) ob++;
      else if (x < 0) L++; else R++;
    });
    const N = parts.length, pc = (v) => (100 * v / N).toFixed(0);
    const mx = parts.reduce((s, p) => s + p[0], 0) / N;
    document.getElementById('fm-read').innerHTML =
      `${st.steps} 歩：左へ <b>${pc(L)}%</b>・右へ <b>${pc(R)}%</b>・障害物の中 <b>${pc(ob)}%</b>（400 本の雑音から）。` +
      `行き先の横の平均 ${mx.toFixed(2)}、お手本の横の平均 ${(modes().reduce((s, { m, p }) => s + p * m[0], 0)).toFixed(2)}。`;
  }
  function play() {
    run();
    const t0 = performance.now(), dur = 1400;
    cancelAnimationFrame(st.anim);
    const tick = (now) => {
      const prog = Math.max(0, Math.min(1, (now - t0) / dur));
      draw(prog);
      if (prog < 1) st.anim = requestAnimationFrame(tick);
    };
    st.anim = requestAnimationFrame(tick);
  }
  document.querySelectorAll('#fm-steps button').forEach((b) => b.addEventListener('click', () => {
    document.querySelectorAll('#fm-steps button').forEach((c) => c.setAttribute('aria-pressed', c === b));
    st.steps = +b.dataset.n; play();
  }));
  const pl = document.getElementById('fm-pl'), ss = document.getElementById('fm-s');
  pl.addEventListener('input', () => { st.pL = +pl.value / 100; document.getElementById('fm-plv').textContent = pl.value + '%'; play(); });
  ss.addEventListener('input', () => { st.s = +ss.value / 100; document.getElementById('fm-sv').textContent = (+ss.value / 100).toFixed(2); play(); });
  document.getElementById('fm-field').addEventListener('change', (e) => { st.field = e.target.checked; draw(1); });
  document.getElementById('fm-play').addEventListener('click', play);
  play();
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => draw(1));
})();
