// 行動の待ち行列のシミュレータ（論文 3.3 節・Algorithm 1 を簡単にしたもの）。
// 1 刻み Δt ごとに待ち行列の先頭を 1 つ実行する。残りが g·n を下回り、推論が走っていなければ、その時の観測で推論を頼む。
// 推論は ℓ 秒後に終わり、新しい塊のうち「観測から今までに実行した行動」の分を捨てて、待ち行列を置き換える（重なりは新しいほうを使う）。
(() => {
  const cv = document.getElementById('q-cv');
  if (!cv) return;
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const W = 720, H = 250;
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  cv.width = W * dpr; cv.height = H * dpr;
  const ctx = cv.getContext('2d'); ctx.scale(dpr, dpr);
  const $ = (id) => document.getElementById(id);
  const ins = { n: $('q-n'), g: $('q-g'), l: $('q-l'), f: $('q-f') };

  function simulate(n, g, lat, fps, T) {
    const dt = 1 / fps, ticks = Math.round(T / dt);
    let queue = [];               // 各要素：その行動を作った観測の時刻
    let pending = null;           // { obs, done }
    const trace = [], calls = [];
    let idle = 0, ages = [], ncalls = 0, done = 0;
    // 最初の塊（時刻 0 の観測から、ℓ 後に届く）
    pending = { obs: 0, done: lat, at: 0 };
    for (let k = 0; k < ticks; k++) {
      const now = k * dt;
      if (pending && pending.done <= now + 1e-9) {
        const skip = Math.min(n, done - pending.at);
        queue = Array.from({ length: n - skip }, () => pending.obs);
        calls.push([pending.obs, pending.done]);
        pending = null;
      }
      let ran = false;
      if (queue.length) { ages.push(now - queue.shift()); ran = true; done++; } else if (now >= lat) idle++;
      if (!pending && (queue.length < g * n - 1e-9 || !queue.length)) { pending = { obs: now, done: now + lat, at: done }; ncalls++; }
      trace.push([now, queue.length, ran]);
    }
    return { trace, calls, idle: idle / (ticks - Math.ceil(lat / dt)), ages, ncalls, T };
  }
  function draw() {
    const n = +ins.n.value, g = +ins.g.value / 100, lat = +ins.l.value / 1000, fps = +ins.f.value;
    $('q-nv').textContent = n; $('q-gv').textContent = g.toFixed(2); $('q-lv').textContent = (lat * 1000).toFixed(0) + ' ms'; $('q-fv').textContent = fps;
    const T = 6, r = simulate(n, g, lat, fps, T + lat);
    const ink = css('--ink'), shu = css('--shu'), muted = css('--muted'), rule = css('--rule'), ai = css('--ai');
    ctx.clearRect(0, 0, W, H); ctx.fillStyle = css('--paper2'); ctx.fillRect(0, 0, W, H);
    const L = 44, R = W - 10, top = 14, bot = H - 58;
    const tx = (t) => L + (t - lat) / T * (R - L);
    const qy = (q) => bot - q / n * (bot - top);
    // しきい値
    ctx.strokeStyle = shu; ctx.setLineDash([4, 3]); ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(L, qy(g * n)); ctx.lineTo(R, qy(g * n)); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = shu; ctx.font = '11px ' + css('--sans'); ctx.textAlign = 'right';
    ctx.fillText(`g·n = ${(g * n).toFixed(1)}`, R, qy(g * n) - 4);
    // 軸
    ctx.strokeStyle = ink; ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(L, top); ctx.lineTo(L, bot); ctx.lineTo(R, bot); ctx.stroke();
    ctx.fillStyle = muted; ctx.textAlign = 'right'; ctx.font = '10.5px ' + css('--mono');
    ctx.fillText(n, L - 4, top + 4); ctx.fillText('0', L - 4, bot + 3);
    ctx.save(); ctx.translate(12, (top + bot) / 2); ctx.rotate(-Math.PI / 2); ctx.textAlign = 'center'; ctx.font = '11px ' + css('--sans'); ctx.fillText('待ち行列の残り', 0, 0); ctx.restore();
    // 止まっている刻み
    const dtk = 1 / fps;
    r.trace.forEach(([t, , ran]) => {
      if (t < lat || ran) return;
      ctx.fillStyle = 'rgba(200,60,40,.25)'; ctx.fillRect(tx(t), top, Math.max(1, dtk / T * (R - L)), bot - top);
    });
    // 待ち行列
    ctx.strokeStyle = ink; ctx.lineWidth = 1.6; ctx.beginPath();
    let first = true;
    r.trace.forEach(([t, q]) => { if (t < lat) return; const x = tx(t), y = qy(q); if (first) { ctx.moveTo(x, y); first = false; } else ctx.lineTo(x, y); });
    ctx.stroke();
    // 推論（観測→届く）
    r.calls.forEach(([o, d], i) => {
      if (d < lat) return;
      const y = bot + 16 + (i % 2) * 8;
      ctx.strokeStyle = ai; ctx.lineWidth = 3;
      ctx.beginPath(); ctx.moveTo(Math.max(L, tx(o)), y); ctx.lineTo(Math.min(R, tx(d)), y); ctx.stroke();
    });
    ctx.fillStyle = muted; ctx.textAlign = 'left'; ctx.font = '11px ' + css('--sans');
    ctx.fillText('推論（観測を撮ってから塊が届くまで）', L, H - 18);
    ctx.textAlign = 'right'; ctx.font = '10.5px ' + css('--mono');
    for (let s = 0; s <= T; s++) ctx.fillText(s + ' s', tx(lat + s) + (s === 0 ? 14 : 0), H - 4);
    // 読み
    const ages = r.ages;
    const mean = ages.reduce((a, b) => a + b, 0) / Math.max(1, ages.length), mx = Math.max(...ages);
    const need = lat * fps / n;
    $('q-read').innerHTML =
      `止まっている時間 <b>${(100 * r.idle).toFixed(1)}%</b>・推論 <b>${(r.ncalls / (T + lat)).toFixed(1)} 回/秒</b>・実行した行動の元の観測の古さ 平均 <b>${(mean * 1000).toFixed(0)} ms</b>（最大 ${(mx * 1000).toFixed(0)} ms）<br>` +
      `止まらない条件 g ≥ ℓ/(n·Δt) = ${need.toFixed(2)} … ${g >= need - 1e-9 ? '<b>満たす</b>' : '満たさない'}`;
  }
  Object.values(ins).forEach((el) => el.addEventListener('input', draw));
  document.querySelectorAll('#q-preset button').forEach((b) => b.addEventListener('click', () => {
    const [n, g, l, f] = b.dataset.v.split(',').map(Number);
    ins.n.value = n; ins.g.value = g; ins.l.value = l; ins.f.value = f; draw();
  }));
  draw();
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', draw);
})();
