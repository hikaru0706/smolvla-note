// 実験のページ：公開の SmolVLA（lerobot/smolvla_libero）を LIBERO-Object で動かして手元で記録したもの（tools/lab.py・tools/rollout.py）を描く。
// 座標はすべて、前のカメラを 512×512 で描いて 180° 回した画像（モデルが見る向き）のピクセル。
(() => {
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const DIMS = ['手先 x', '手先 y', '手先 z', '回転 x', '回転 y', '回転 z', '指'];
  const cache = {};
  const loadImg = (src) => new Promise((ok) => { const im = new Image(); im.onload = () => ok(im); im.src = src; });
  async function scene(step) {
    if (!cache[step]) {
      cache[step] = Promise.all([
        fetch(`/lab/obj${step}.json`).then((r) => r.json()),
        loadImg(`/lab/obj${step}_front.jpg`),
        loadImg(`/lab/obj${step}_wrist.jpg`),
      ]).then(([d, front, wrist]) => ({ d, front, wrist }));
    }
    return cache[step];
  }
  function setup(cv, W, H) {
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    cv.width = W * dpr; cv.height = H * dpr;
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return ctx;
  }
  function seg(id, onPick) {
    const el = document.getElementById(id);
    if (!el) return;
    el.querySelectorAll('button').forEach((b) => b.addEventListener('click', () => {
      el.querySelectorAll('button').forEach((c) => c.setAttribute('aria-pressed', c === b));
      onPick(b.dataset.v);
    }));
  }
  function poly(ctx, pts, sc, ox, oy) {
    ctx.beginPath();
    pts.forEach(([x, y], i) => (i ? ctx.lineTo(ox + x * sc, oy + y * sc) : ctx.moveTo(ox + x * sc, oy + y * sc)));
    ctx.stroke();
  }
  const redrawers = [];
  window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => redrawers.forEach((f) => f()));

  // ---------- 1. 雑音から行動ができる 10 歩 ----------
  (() => {
    const cv = document.getElementById('jk-cv');
    if (!cv) return;
    const W = 720, H = 372, S = 360, sc = S / 512;
    const ctx = setup(cv, W, H);
    const st = { step: 0, seed: 0, k: 10, mode: 'k', data: null };
    const kin = document.getElementById('jk-k');
    async function load() { st.data = await scene(st.step); draw(); }
    function x0At(d, s, k) { return k >= 10 ? d.x[s][10] : d.x0hat[s][k]; }
    function draw() {
      if (!st.data) return;
      const { d, front } = st.data;
      const ink = css('--ink'), shu = css('--shu'), muted = css('--muted'), rule = css('--rule'), paper = css('--paper2');
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = paper; ctx.fillRect(0, 0, W, H);
      ctx.drawImage(front, 0, 6, S, S);
      const oy = 6;
      const paths = st.mode === '1' ? d.paths1 : d.paths.map((p, s) => (st.k >= 10 ? p : d.paths_k[s][st.k]));
      ctx.lineJoin = 'round';
      paths.forEach((p, s) => {
        if (s === st.seed) return;
        ctx.strokeStyle = '#ffffff'; ctx.globalAlpha = .55; ctx.lineWidth = 1.2; poly(ctx, p, sc, 0, oy);
      });
      ctx.globalAlpha = 1;
      const p = paths[st.seed];
      ctx.strokeStyle = '#000'; ctx.lineWidth = 4; ctx.globalAlpha = .35; poly(ctx, p, sc, 0, oy); ctx.globalAlpha = 1;
      ctx.strokeStyle = '#ffd34d'; ctx.lineWidth = 2.2; poly(ctx, p, sc, 0, oy);
      const e = p[p.length - 1];
      ctx.fillStyle = '#ffd34d'; ctx.beginPath(); ctx.arc(e[0] * sc, oy + e[1] * sc, 4, 0, 7); ctx.fill();
      ctx.strokeStyle = '#000'; ctx.lineWidth = 1; ctx.stroke();
      const e0 = d.eef0;
      ctx.strokeStyle = '#fff'; ctx.lineWidth = 1.5; ctx.strokeRect(e0[0] * sc - 5, oy + e0[1] * sc - 5, 10, 10);
      // 右：選んだ種の 7 次元
      const X = 380, CW = W - X - 6, rowH = (H - 26) / 7;
      const xt = d.x[st.seed][Math.min(st.k, 10)];
      const xh = x0At(d, st.seed, Math.min(st.k, 10));
      const fin = d.x[st.seed][10];
      ctx.font = '11px ' + css('--sans'); ctx.textBaseline = 'middle';
      for (let j = 0; j < 7; j++) {
        const y0 = 6 + j * rowH, mid = y0 + rowH / 2, amp = rowH / 2 - 3;
        const Y = (v) => mid - Math.max(-3, Math.min(3, v)) / 3 * amp;
        ctx.strokeStyle = rule; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(X + 46, mid); ctx.lineTo(X + CW, mid); ctx.stroke();
        ctx.fillStyle = muted; ctx.textAlign = 'left'; ctx.fillText(DIMS[j], X, mid);
        const xs = (t) => X + 46 + t / 49 * (CW - 46);
        const line = (arr, color, w, dash) => {
          ctx.strokeStyle = color; ctx.lineWidth = w; ctx.setLineDash(dash || []);
          ctx.beginPath(); arr.forEach((a, t) => (t ? ctx.lineTo(xs(t), Y(a[j])) : ctx.moveTo(xs(t), Y(a[j])))); ctx.stroke();
          ctx.setLineDash([]);
        };
        if (st.mode !== '1') {
          if (st.k < 10) line(xt, muted, 1, [2, 2]);
          line(fin, ink, 1, [5, 3]);
          line(xh, shu, 1.8);
        } else {
          line(fin, ink, 1, [5, 3]);
          line(d.by_steps0['1'], shu, 1.8);
        }
      }
      ctx.fillStyle = muted; ctx.textAlign = 'left';
      ctx.fillText('0', X + 46, H - 10); ctx.textAlign = 'right'; ctx.fillText('50 歩目', X + CW, H - 10);
      ctx.textAlign = 'center'; ctx.fillText('行動の塊（正規化した値、±3 で切る）', X + 46 + (CW - 46) / 2, H - 10);
      readout();
    }
    function readout() {
      const { d } = st.data;
      const k = st.k;
      let sp = 0, n = 0;
      if (st.mode !== '1') {
        const arr = d.x0hat.map((_, s) => x0At(d, s, k));
        for (let t = 0; t < 50; t++) for (let j = 0; j < 7; j++) {
          const v = arr.map((a) => a[t][j]);
          const m = v.reduce((a, b) => a + b, 0) / v.length;
          sp += Math.sqrt(v.reduce((a, b) => a + (b - m) ** 2, 0) / (v.length - 1)); n++;
        }
      }
      const el = document.getElementById('jk-read');
      if (st.mode === '1') {
        el.innerHTML = `1 歩で解いた答え（どの雑音からでも、理屈の上では平均になる）。8 つの種のばらつき <b>${d.spread['1'].toFixed(3)}</b>、50 歩で解いた答えからのずれ ${d.dist50['1'].toFixed(3)}。場面 ${d.step} 歩目。`;
      } else if (k >= 10) {
        el.innerHTML = `10 歩を終えた行動の塊（実際に使う答え）。8 つの種のばらつき <b>${(sp / n).toFixed(3)}</b>。黄色の線：種 ${st.seed + 1} の 50 歩を実行したときの手先、白：ほかの 7 つの種。`;
      } else {
        el.innerHTML = `${k + 1} 歩目の前（τ = ${(1 - k / 10).toFixed(1)}）。専門家の速度から見積もったきれいな行動 x̂₀ = x − τ·v（緑）と、それを実行したときの手先（黄）。8 つの種の見積もりのばらつき <b>${(sp / n).toFixed(3)}</b>。灰の点線は今の x_τ、黒の破線は 10 歩の答え。`;
      }
      document.getElementById('jk-kv').textContent = k >= 10 ? '完成' : `${k + 1} 歩目`;
    }
    seg('jk-scene', (v) => { st.step = +v; load(); });
    seg('jk-seed', (v) => { st.seed = +v; draw(); });
    seg('jk-mode', (v) => { st.mode = v; kin.disabled = v === '1'; draw(); });
    kin.addEventListener('input', () => { st.k = +kin.value; draw(); });
    redrawers.push(draw);
    load();
  })();

  // ---------- 2. 行動のトークンが見ている先 ----------
  (() => {
    const cv = document.getElementById('at-cv');
    if (!cv) return;
    const W = 720, H = 352, S = 352;
    const ctx = setup(cv, W, H);
    const st = { step: 0, layer: 0, k: '0', data: null };
    const lin = document.getElementById('at-l');
    async function load() { st.data = await scene(st.step); draw(); }
    function heat(img, x0, vals, vmax) {
      ctx.drawImage(img, x0, 0, S, S);
      const c = S / 8;
      for (let i = 0; i < 64; i++) {
        const a = Math.min(1, vals[i] / vmax);
        ctx.fillStyle = `rgba(0,0,0,${0.8 * (1 - a) ** 1.3})`;
        ctx.fillRect(x0 + (i % 8) * c, Math.floor(i / 8) * c, c, c);
      }
      // 一番よく見られている 3 マスを枠で
      [...vals.keys()].sort((p, q) => vals[q] - vals[p]).slice(0, 3).forEach((i) => {
        ctx.strokeStyle = '#ffd34d'; ctx.lineWidth = 2;
        ctx.strokeRect(x0 + (i % 8) * c + 1, Math.floor(i / 8) * c + 1, c - 2, c - 2);
      });
      ctx.strokeStyle = 'rgba(255,255,255,.18)'; ctx.lineWidth = 1;
      for (let i = 1; i < 8; i++) {
        ctx.beginPath(); ctx.moveTo(x0 + i * c, 0); ctx.lineTo(x0 + i * c, S); ctx.moveTo(x0, i * c); ctx.lineTo(x0 + S, i * c); ctx.stroke();
      }
    }
    function draw() {
      if (!st.data) return;
      const { d, front, wrist } = st.data;
      const a = d.attn[st.k][st.layer];
      const f = a.slice(0, 64), w = a.slice(64, 128);
      const vmax = Math.max(...f, ...w, 1e-6);
      ctx.clearRect(0, 0, W, H);
      heat(front, 0, f, vmax);
      heat(wrist, W - S, w, vmax);
      ctx.font = '12px ' + css('--sans'); ctx.fillStyle = '#fff'; ctx.textAlign = 'left'; ctx.textBaseline = 'top';
      ctx.fillText('前のカメラ（camera1）', 6, 6); ctx.fillText('手首のカメラ（camera2）', W - S + 6, 6);
      const sum = (arr) => arr.reduce((p, q) => p + q, 0);
      const nl = d.lang_valid;
      const lang = a.slice(128, 128 + 48), state = a[176], acts = a.length > 177 ? sum(a.slice(177)) : 0;
      const sa = st.layer % 2 === 0;
      document.getElementById('at-lv').textContent = `第 ${st.layer + 1} 層（${sa ? '自己注意' : '交差注意'}）`;
      const pc = (v) => (100 * v).toFixed(0) + '%';
      document.getElementById('at-read').innerHTML =
        `行動のトークンの注意の配分（頭・50 個の行動・8 つの種で平均）：前のカメラ <b>${pc(sum(f))}</b>・手首のカメラ <b>${pc(sum(w))}</b>・文 <b>${pc(sum(lang))}</b>・状態 <b>${pc(state)}</b>` +
        (sa ? `・行動どうし <b>${pc(acts)}</b>` : '・行動どうし —（交差注意の層は見ない）');
      const lmax = Math.max(...lang.slice(0, nl), 1e-6);
      const box = document.getElementById('at-words');
      box.innerHTML = '';
      d.words.slice(0, nl).forEach((wd, i) => {
        const s = document.createElement('span');
        s.textContent = wd.replace(/\n/, '⏎');
        s.style.background = `color-mix(in srgb, var(--shu) ${Math.round(85 * lang[i] / lmax)}%, transparent)`;
        s.title = pc(lang[i]);
        box.appendChild(s);
      });
    }
    seg('at-scene', (v) => { st.step = +v; load(); });
    seg('at-k', (v) => { st.k = v; draw(); });
    lin.addEventListener('input', () => { st.layer = +lin.value - 1; draw(); });
    redrawers.push(draw);
    load();
  })();

  // ---------- 3. 指示の文を変える ----------
  (() => {
    const cv = document.getElementById('kt-cv');
    if (!cv) return;
    const W = 720, H = 420, S = 420, sc = S / 512;
    const ctx = setup(cv, W, H);
    const NAMES = { alphabet_soup_1: 'スープ', basket_1: 'かご', salad_dressing_1: 'ドレッシング', cream_cheese_1: 'クリームチーズ', milk_1: '牛乳', tomato_sauce_1: 'トマトソース', butter_1: 'バター' };
    const st = { i: 0, d: null, img: null };
    function draw() {
      if (!st.d) return;
      const { d, img } = st;
      const run = d.runs[st.i];
      const ink = css('--ink'), shu = css('--shu'), muted = css('--muted'), rule = css('--rule');
      ctx.clearRect(0, 0, W, H);
      ctx.fillStyle = css('--paper2'); ctx.fillRect(0, 0, W, H);
      ctx.drawImage(img, 0, 0, S, S);
      ctx.font = '11.5px ' + css('--sans'); ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      Object.entries(d.objects).forEach(([k, [x, y]]) => {
        const lab = NAMES[k] || k, tw = ctx.measureText(lab).width + 8;
        ctx.fillStyle = 'rgba(0,0,0,.62)'; ctx.fillRect(x * sc - tw / 2, y * sc + 8, tw, 16);
        ctx.fillStyle = '#fff'; ctx.fillText(lab, x * sc, y * sc + 16);
        ctx.beginPath(); ctx.arc(x * sc, y * sc, 2.5, 0, 7); ctx.fill();
      });
      ctx.lineJoin = 'round';
      ctx.strokeStyle = '#000'; ctx.globalAlpha = .35; ctx.lineWidth = 4.5; poly(ctx, run.path, sc, 0, 0); ctx.globalAlpha = 1;
      ctx.strokeStyle = '#ffd34d'; ctx.lineWidth = 2.2; poly(ctx, run.path, sc, 0, 0);
      run.grip.forEach((g, t) => {
        if (g > 0 && (t === 0 || run.grip[t - 1] <= 0)) {
          const [x, y] = run.path[t + 1];
          ctx.fillStyle = '#ff5a3c'; ctx.beginPath(); ctx.arc(x * sc, y * sc, 5, 0, 7); ctx.fill();
          ctx.strokeStyle = '#000'; ctx.lineWidth = 1; ctx.stroke();
        }
      });
      const si = run.end_names.indexOf('alphabet_soup_1');
      if (si >= 0) {
        const [x, y] = run.end[si];
        ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.setLineDash([3, 2]);
        ctx.beginPath(); ctx.arc(x * sc, y * sc, 11, 0, 7); ctx.stroke(); ctx.setLineDash([]);
      }
      // 右：手先の高さと指
      const X = S + 22, CW = W - X - 8, top = 26, ch = 230;
      ctx.fillStyle = ink; ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic'; ctx.font = '12px ' + css('--sans');
      ctx.fillText('手先の高さ（m）と指', X, 16);
      const n = run.z.length, tx = (t) => X + t / 279 * CW;
      const zy = (z) => top + ch - (z - 0) / 0.3 * ch;
      ctx.strokeStyle = rule; ctx.lineWidth = 1;
      [0, 0.1, 0.2, 0.3].forEach((z) => {
        ctx.beginPath(); ctx.moveTo(X, zy(z)); ctx.lineTo(X + CW, zy(z)); ctx.stroke();
        ctx.fillStyle = muted; ctx.font = '10.5px ' + css('--mono'); ctx.fillText(z.toFixed(1), X + CW - 22, zy(z) - 3);
      });
      run.grip.forEach((g, t) => { if (g > 0) { ctx.fillStyle = 'rgba(255,90,60,.22)'; ctx.fillRect(tx(t), top, CW / 279 + .5, ch); } });
      ctx.strokeStyle = shu; ctx.lineWidth = 1.8;
      ctx.beginPath(); run.z.forEach((z, t) => (t ? ctx.lineTo(tx(t), zy(z)) : ctx.moveTo(tx(t), zy(z)))); ctx.stroke();
      ctx.fillStyle = muted; ctx.font = '10.5px ' + css('--mono');
      ctx.fillText('0', X, top + ch + 14); ctx.textAlign = 'right'; ctx.fillText('280 歩', X + CW, top + ch + 14);
      ctx.textAlign = 'left'; ctx.font = '11.5px ' + css('--sans');
      ctx.fillStyle = 'rgba(255,90,60,.6)'; ctx.fillRect(X, top + ch + 26, 12, 10);
      ctx.fillStyle = muted; ctx.fillText('指を閉じている間', X + 18, top + ch + 35);
      const moved = Object.entries(run.moved).filter(([, v]) => v > 0.005).map(([k, v]) => `${NAMES[k]} ${(v * 100).toFixed(0)} cm`);
      const lines = [
        `${run.steps} 歩で${run.success ? '成功（スープがかごの中）' : '終わり（成功の判定なし）'}`,
        `動いた物：${moved.length ? moved.join('、') : 'なし'}`,
        `かごの真上にある物：${run.in_basket.length ? run.in_basket.map((k) => NAMES[k]).join('、') : 'なし'}`,
      ];
      ctx.fillStyle = ink;
      lines.forEach((l, i) => ctx.fillText(l, X, top + ch + 62 + i * 19));
    }
    document.querySelectorAll('#kt-runs tbody tr').forEach((tr, i) => {
      tr.addEventListener('click', () => {
        document.querySelectorAll('#kt-runs tbody tr').forEach((t) => t.classList.toggle('me', t === tr));
        st.i = i; draw();
      });
    });
    Promise.all([fetch('/lab/kotoba.json').then((r) => r.json()), loadImg('/lab/kotoba_front.jpg')]).then(([d, img]) => {
      st.d = d; st.img = img; draw();
    });
    redrawers.push(draw);
  })();
})();
