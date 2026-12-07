/* 美股多维分析终端前端逻辑 */
'use strict';

const state = {
  cards: [],
  macro: [],
  config: null,
  current: null,
  semis: [],
  semisOrder: [],
};

const $ = (sel) => document.querySelector(sel);
const el = (tag, cls, html) => {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (html !== undefined) node.innerHTML = html;
  return node;
};
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) =>
  ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const pct = (v, digits = 1) => v === null || v === undefined ? '—' : (v * 100).toFixed(digits) + '%';
const signed = (v, digits = 1) => v === null || v === undefined ? '—' : (v >= 0 ? '+' : '') + v.toFixed(digits);
const cls = (v) => v > 0 ? 'pos' : (v < 0 ? 'neg' : '');

function showLoading(text) {
  $('#loading-text').textContent = text || '加载中';
  $('#loading').hidden = false;
}
function hideLoading() { $('#loading').hidden = true; }

async function api(path) {
  const res = await fetch(path);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try { detail = (await res.json()).detail || detail; } catch (_) {}
    throw new Error(detail);
  }
  return res.json();
}

/* ───────── 评分卡列表 ───────── */

function ratingClass(rating) {
  if (['强烈看多', '偏多'].includes(rating)) return 'r-up';
  if (['偏空', '看空'].includes(rating)) return 'r-down';
  return 'r-mid';
}

function barHtml(score) {
  const width = Math.min(Math.abs(score), 100) / 2;
  const left = score >= 0 ? 50 : 50 - width;
  return `<div class="bar"><span class="bar-mid"></span>
    <span class="bar-fill ${score >= 0 ? 'pos' : 'neg'}"
          style="left:${left}%;width:${width}%"></span></div>`;
}

function renderCards() {
  const host = $('#cards');
  host.innerHTML = '';
  if (!state.cards.length) {
    host.appendChild(el('div', 'empty', '没有可分析的标的，请检查 config.yaml 的 watchlist。'));
    return;
  }
  for (const card of state.cards) {
    if (card.error) {
      const row = el('div', 'card');
      row.appendChild(el('div', 'card-id',
        `<div class="card-symbol"><b>${esc(card.symbol)}</b></div>`));
      row.appendChild(el('div', 'error', esc(card.error)));
      row.appendChild(el('div', 'card-rate', '<span class="rating r-mid">无法分析</span>'));
      host.appendChild(row);
      continue;
    }
    const row = el('div', 'card');
    row.appendChild(el('div', 'card-id', `
      <div class="card-symbol">
        <b>${esc(card.symbol)}</b>
        <span class="card-price ${cls(card.change_pct)}">${card.price.toFixed(2)}</span>
      </div>
      <div class="card-name" title="${esc(card.name)}">${esc(card.name)}</div>
      ${card.sector ? `<span class="card-sector">${esc(card.sector)}</span>` : ''}
    `));

    const dims = el('div', 'dims');
    for (const f of card.factors) {
      if (!f.metrics.length) continue;
      dims.appendChild(el('div', 'dim-row', `
        <span class="dim-label">${esc(f.label)}</span>
        ${barHtml(f.score)}
        <span class="dim-value ${cls(f.score)}">${signed(f.score, 0)}</span>
      `));
    }
    row.appendChild(dims);

    const divCount = card.divergences.length;
    const rankText = card.rank ? `第 ${card.rank}/${card.pool_size} 名` : '';
    row.appendChild(el('div', 'card-rate', `
      <span class="rating ${ratingClass(card.rating)}">${esc(card.rating)}</span>
      <div class="total ${cls(card.score)}">${signed(card.score, 1)}</div>
      <div class="conf">${esc(rankText)} · 置信度 ${esc(card.confidence)}</div>
      ${divCount ? `<div class="divflag">${divCount} 处维度分歧</div>` : ''}
    `));

    row.addEventListener('click', () => openDetail(card.symbol));
    host.appendChild(row);
  }
}

/* ───────── 详情抽屉 ───────── */

function priceChart(history) {
  if (!history || history.length < 2) return '';
  const w = 760, h = 200, pad = 8;
  const closes = history.map((d) => d.close);
  const min = Math.min(...closes), max = Math.max(...closes);
  const span = max - min || 1;
  const stepX = (w - pad * 2) / (history.length - 1);
  const y = (v) => pad + (h - pad * 2) * (1 - (v - min) / span);
  const points = closes.map((v, i) => `${(pad + i * stepX).toFixed(1)},${y(v).toFixed(1)}`).join(' ');
  const rising = closes[closes.length - 1] >= closes[0];
  const stroke = rising ? 'var(--up)' : 'var(--down)';
  return `<div class="chart-wrap">
    <svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" role="img"
         aria-label="近一年收盘价走势">
      <polyline points="${points}" fill="none" stroke="${stroke}" stroke-width="1.6"/>
    </svg>
    <div class="muted" style="display:flex;justify-content:space-between">
      <span>${history[0].date}</span>
      <span>区间 ${min.toFixed(2)} ~ ${max.toFixed(2)}</span>
      <span>${history[history.length - 1].date}</span>
    </div>
  </div>`;
}

function factorTable(factor) {
  const rows = factor.metrics.map((m) => `
    <tr>
      <td>${esc(m.label)}</td>
      <td class="num">${esc(m.display)}</td>
      <td class="num"><span class="${cls(m.score)}">${signed(m.score, 0)}</span></td>
      <td class="note">${esc(m.note)}</td>
    </tr>`).join('');
  return `
    <div class="factor-head">
      <b>${esc(factor.label)}</b>
      <span class="muted">权重 ${(factor.weight).toFixed(1)} · ${esc(factor.stance)}</span>
      <span class="fscore ${cls(factor.score)}">${signed(factor.score, 1)}</span>
    </div>
    <div class="factor-summary">${esc(factor.summary)}</div>
    ${rows ? `<table class="metrics">
      <thead><tr><th>指标</th><th style="text-align:right">数值</th>
      <th style="text-align:right">得分</th><th>解读</th></tr></thead>
      <tbody>${rows}</tbody></table>` : ''}
    ${factor.warnings.length ? `<p class="muted" style="padding:4px 10px">⚠ ${esc(factor.warnings.join('；'))}</p>` : ''}`;
}

function signalTable(signals) {
  const entries = Object.entries(signals || {});
  if (!entries.length) return '<p class="muted">历史样本不足，无法统计信号胜率。</p>';
  const rows = entries.map(([, v]) => {
    const cells = ['5', '20', '60'].map((h) => {
      const s = v.horizons[h];
      if (!s) return '<td class="num">—</td>';
      return `<td class="num">${pct(s.win_rate, 0)}<br>
        <span class="muted ${cls(s.edge)}">${signed(s.edge * 100, 2)}%</span></td>`;
    }).join('');
    return `<tr><td>${esc(v.label)}</td>
      <td class="num">${Object.values(v.horizons)[0]?.samples ?? '—'}</td>${cells}</tr>`;
  }).join('');
  return `<table class="metrics">
    <thead><tr><th>信号</th><th style="text-align:right">样本</th>
      <th style="text-align:right">5日胜率<br><span class="muted">超额</span></th>
      <th style="text-align:right">20日胜率<br><span class="muted">超额</span></th>
      <th style="text-align:right">60日胜率<br><span class="muted">超额</span></th>
    </tr></thead><tbody>${rows}</tbody></table>
    <p class="muted" style="margin-top:6px">超额 = 信号触发后的平均收益 − 同期无条件持有收益。
    超额为负说明该信号不如直接持有。</p>`;
}

function compositeTable(validation) {
  if (!validation || validation.labels === undefined) {
    return '<p class="muted">样本不足，无法做评分分档回测。</p>';
  }
  const rows = validation.labels.map((label, i) => `
    <tr>
      <td>${esc(label)}</td>
      <td class="num">${validation.samples[i]}</td>
      <td class="num">${pct(validation.win_rates[i], 1)}</td>
      <td class="num"><span class="${cls(validation.avg_returns[i])}">${signed(validation.avg_returns[i] * 100, 2)}%</span></td>
    </tr>`).join('');
  return `<table class="metrics">
    <thead><tr><th>评分档位</th><th style="text-align:right">样本</th>
      <th style="text-align:right">胜率</th><th style="text-align:right">${validation.horizon}日均收益</th></tr></thead>
    <tbody>${rows}</tbody></table>`;
}

async function openDetail(symbol) {
  showLoading(`分析 ${symbol}`);
  try {
    const data = await api(`/api/detail/${encodeURIComponent(symbol)}`);
    state.current = data;
    const card = data.card;
    $('#d-title').textContent = `${card.symbol} ${card.name}`;
    $('#d-sub').textContent = [card.sector, `综合 ${signed(card.score, 1)}`,
      card.rating, card.rank ? `池内第 ${card.rank}/${card.pool_size}` : '',
      `置信度 ${card.confidence}`].filter(Boolean).join(' · ');

    const body = $('#d-body');
    body.innerHTML = '';

    if (card.divergences.length) {
      const block = el('div', 'block', '<h3>维度分歧（重点看这里）</h3>');
      for (const d of card.divergences) {
        block.appendChild(el('div', 'divergence',
          `<b>${esc(d.bullish)}</b> vs <b>${esc(d.bearish)}</b>　${esc(d.description)}`));
      }
      body.appendChild(block);
    }

    if (card.highlights.length || card.concerns.length) {
      const block = el('div', 'block', '<h3>结论</h3>');
      if (card.highlights.length) {
        block.appendChild(el('ul', 'points good',
          card.highlights.map((h) => `<li>${esc(h)}</li>`).join('')));
      }
      if (card.concerns.length) {
        block.appendChild(el('ul', 'points bad',
          card.concerns.map((c) => `<li>${esc(c)}</li>`).join('')));
      }
      body.appendChild(block);
    }

    const priceBlock = el('div', 'block', `<h3>近一年走势　${card.price.toFixed(2)}
      <span class="${cls(card.change_pct)}" style="font-size:13px">${signed(card.change_pct * 100, 2)}%</span></h3>
      ${priceChart(data.history)}`);
    body.appendChild(priceBlock);

    const factorBlock = el('div', 'block', '<h3>五维明细</h3>');
    for (const f of card.factors) factorBlock.insertAdjacentHTML('beforeend', factorTable(f));
    body.appendChild(factorBlock);

    const sigBlock = el('div', 'block', '<h3>信号历史胜率（近5年回测）</h3>' + signalTable(data.signals));
    body.appendChild(sigBlock);

    const compBlock = el('div', 'block',
      `<h3>本标的评分分档回测</h3>${compositeTable(data.composite_validation)}
       ${data.composite_validation && data.composite_validation.conclusion
         ? `<div class="verdict ${data.composite_validation.valid ? 'v-good' : 'v-bad'}" style="margin-top:10px">
              <strong>有效性结论：</strong>${esc(data.composite_validation.conclusion)}
            </div>` : ''}`);
    body.appendChild(compBlock);

    $('#drawer').hidden = false;
    document.body.style.overflow = 'hidden';
  } catch (err) {
    alert(`加载 ${symbol} 失败：${err.message}`);
  } finally {
    hideLoading();
  }
}

function closeDrawer() {
  $('#drawer').hidden = true;
  document.body.style.overflow = '';
}

/* ───────── 实时跟踪 ───────── */

function intradayChart(series, isIndex) {
  const closes = series.close || [];
  if (closes.length < 2) return '<div class="muted" style="padding:8px 0">分时数据不足</div>';
  const W = 360, H = 120, pad = 6;
  const prev = series.prev_close;
  const values = prev ? [...closes, prev] : closes;
  let min = Math.min(...values), max = Math.max(...values);
  const span = (max - min) || 1;
  min -= span * 0.08; max += span * 0.08;
  const step = (W - pad * 2) / (closes.length - 1);
  const y = (v) => pad + (H - pad * 2) * (1 - (v - min) / (max - min));
  const pts = closes.map((v, i) => `${(pad + i * step).toFixed(1)},${y(v).toFixed(1)}`).join(' ');
  const rising = prev ? closes[closes.length - 1] >= prev : closes[closes.length - 1] >= closes[0];
  const color = rising ? 'var(--up)' : 'var(--down)';
  let ref = '';
  if (prev) {
    const yy = y(prev);
    ref = `<line x1="${pad}" y1="${yy.toFixed(1)}" x2="${W - pad}" y2="${yy.toFixed(1)}"
      stroke="var(--text-3)" stroke-width="0.8" stroke-dasharray="3 3"/>
      <text x="${W - pad}" y="${(yy - 3).toFixed(1)}" font-size="9"
        fill="var(--text-3)" text-anchor="end">昨收 ${prev}</text>`;
  }
  const last = closes[closes.length - 1];
  return `<svg viewBox="0 0 ${W} ${H}" class="rt-spark" role="img" aria-label="日内分时走势">
    ${ref}<polyline points="${pts}" fill="none" stroke="${color}" stroke-width="1.6"/>
    <circle cx="${(pad + (closes.length - 1) * step).toFixed(1)}" cy="${y(last).toFixed(1)}"
      r="2.5" fill="${color}"/>
  </svg>`;
}

function rtCard(r) {
  if (r.error) {
    return `<div class="rt-card"><div class="rt-head"><b>${esc(r.symbol)}</b>
      <span>${esc(r.name)}</span></div><div class="error">${esc(r.error)}</div></div>`;
  }
  const t = r.trend || {};
  const maRows = ['ma5', 'ma20', 'ma60'].filter((k) => t[k] !== undefined).map((k) => {
    const diff = t[`vs_${k}`];
    return `<div class="rt-ma"><span>${k.toUpperCase()}</span>
      <span class="num">${t[k]}</span>
      <span class="num ${cls(diff)}">${signed(diff, 1)}%</span></div>`;
  }).join('');
  const rel = r.relative_intraday;
  return `<div class="rt-card ${r.stale ? 'is-stale' : ''}">
    <div class="rt-head">
      <div>
        <b>${esc(r.symbol)}</b> <span class="rt-name">${esc(r.name)}</span>
        ${r.is_index ? '<span class="tag">指数</span>' : ''}
      </div>
      <span class="rt-age ${r.stale ? 'warn' : ''}">${r.stale ? '陈旧' : '实时'}
        · ${r.minutes_since_last_bar}分前</span>
    </div>
    <div class="rt-price">
      <span class="px">${r.price.toFixed(2)}</span>
      <span class="chg ${cls(r.change_pct)}">${signed(r.change, 2)}
        (${signed(r.change_pct, 2)}%)</span>
    </div>
    ${r.stale ? `<div class="rt-stale">⚠ ${esc(r.stale_note)}</div>` : ''}
    ${intradayChart(r.series, r.is_index)}
    <div class="rt-range">
      <span class="num">${r.day_low}</span>
      <div class="rt-bar"><span class="rt-fill" style="left:0;width:${r.range_position}%"></span>
        <span class="rt-dot" style="left:${r.range_position}%"></span></div>
      <span class="num">${r.day_high}</span>
    </div>
    <div class="rt-meta">
      <span>日内位置 <b>${r.range_position.toFixed(0)}%</b></span>
      <span>昨收 <b class="num">${r.prev_close ?? '—'}</b></span>
      <span>开盘 <b class="num">${r.day_open}</b></span>
    </div>
    ${maRows ? `<div class="rt-mas">${maRows}</div>` : ''}
    <div class="rt-foot">
      <span>RSI(14) <b>${t.rsi14 ?? '—'}</b></span>
      ${rel !== null && rel !== undefined
        ? `<span>日内vs费半 <b class="${cls(rel)}">${signed(rel, 2)}%</b></span>` : ''}
      <span class="muted">${r.bars} 根 · ${esc(r.last_bar_time)}</span>
    </div>
    ${r.volume_note ? `<div class="muted" style="margin-top:4px">${esc(r.volume_note)}</div>` : ''}
  </div>`;
}

function renderRealtime(data) {
  const m = data.market;
  const stateClass = m.is_open ? 'open' : (m.state === 'pre' || m.state === 'after' ? 'ext' : 'closed');
  $('#rt-banner').innerHTML = `
    <div class="rt-banner ${stateClass}">
      <div class="rt-banner-main">
        <span class="rt-dot-ind"></span>
        <b>${esc(m.label)}</b>
        <span>${esc(m.note)}</span>
      </div>
      <div class="rt-banner-time">
        北京时间 ${esc(data.generated_at_bj)}　·　美东 ${esc(data.generated_at.slice(0, 16).replace('T', ' '))}
      </div>
    </div>
    ${m.is_open ? '' : `<div class="notice notice-warn">
      <strong>当前非盘中</strong>
      <span>美股交易时段为美东 09:30–16:00，对应北京时间 22:30–05:00（冬令时）。
      此刻显示的是最近交易时段的数据，不是真实盘中价。</span>
    </div>`}`;

  $('#rt-cards').innerHTML = data.results.map(rtCard).join('');
  $('#rt-stamp').textContent = `更新于 ${data.generated_at_bj}`;
}

function renderTrading(data) {
  const host = $('#rt-trading');
  const usable = data.results.filter((r) => !r.error);
  if (!usable.length) { host.innerHTML = ''; return; }

  const cards = usable.map((r) => {
    const dev = r.deviation_atr;
    const devCls = dev === null ? '' : (dev < 0 ? 'neg' : 'pos');
    const edge = r.edge;
    const levels = Object.entries(r.levels || {})
      .map(([k, v]) => `<span class="lv"><i>${esc(k)}</i><b>${v}</b></span>`).join('');
    const ref = Object.entries(r.reference || {})
      .map(([k, v]) => `<span class="lv"><i>${esc(k)}</i><b>${v}</b></span>`).join('');
    return `<div class="tr-card ${r.trend_day ? 'is-trend' : ''}">
      <div class="tr-head">
        <b>${esc(r.symbol)}</b> <span class="rt-name">${esc(r.name)}</span>
        <span class="tag">${esc(r.regime.label)} ${r.regime.day_return >= 0 ? '+' : ''}${r.regime.day_return}%</span>
        ${r.trend_day ? '<span class="tag tag-warn">趋势日</span>' : ''}
      </div>
      <div class="tr-metrics">
        <div class="tr-m"><span>现价</span><b class="num">${r.price}</b></div>
        <div class="tr-m"><span>VWAP</span><b class="num">${r.vwap ?? '—'}</b></div>
        <div class="tr-m"><span>偏离</span><b class="num ${devCls}">${dev === null ? '—' : signed(dev, 2) + ' ATR'}</b></div>
        <div class="tr-m"><span>日内位置</span><b class="num">${r.range_position.toFixed(0)}%</b></div>
        <div class="tr-m"><span>RSI6</span><b class="num">${r.rsi6}</b></div>
      </div>
      <ul class="tr-sit">${r.situation.map((s) => `<li>${esc(s)}</li>`).join('')}</ul>
      <ul class="tr-notes">${r.notes.map((n) => `<li>${esc(n)}</li>`).join('')}</ul>
      ${edge ? `<div class="tr-edge ${edge.usable ? 'ok' : 'bad'}">
        <b>历史统计（${esc(edge.regime)}）</b>
        ${edge.samples ? `<span>样本 ${edge.samples} · 胜率 ${(edge.win_rate * 100).toFixed(1)}% · 均收益 ${signed(edge.avg_return, 3)}%</span>` : ''}
        <span class="tr-edge-note">${esc(edge.note)}</span>
      </div>` : ''}
      ${ref ? `<div class="tr-levels"><i>参考位</i>${ref}</div>` : ''}
      ${levels ? `<div class="tr-levels"><i>关键位</i>${levels}</div>` : ''}
      ${r.warnings.length ? `<ul class="tr-warn">${r.warnings.map((w) => `<li>${esc(w)}</li>`).join('')}</ul>` : ''}
    </div>`;
  }).join('');

  host.innerHTML = `<div class="block">
    <h3>做T分析：VWAP 偏离 + 关键位 + 量能</h3>
    <div class="notice notice-warn">
      <strong>不是买卖指令</strong>
      <span>这里给的是客观参考位与历史统计，不是操作建议。
      实测结论：VWAP 均值回归<strong>只在上涨日有效</strong>（历史胜率 68-77%），
      <strong>下跌日失效</strong>（44-50%）。所以每个标的都标注了当前行情与该情形的历史表现。
      极端偏离（≥5 倍 ATR）会被识别为趋势日而非回归机会。</span>
    </div>
    <div class="tr-grid">${cards}</div>
  </div>`;
}

async function loadTrading(force) {
  try {
    renderTrading(await api(`/api/trading${force ? '?refresh=true' : ''}`));
  } catch (err) {
    $('#rt-trading').innerHTML = `<div class="error">做T分析加载失败：${esc(err.message)}</div>`;
  }
}

let rtTimer = null;

async function loadRealtime(force) {
  try {
    renderRealtime(await api(`/api/realtime${force ? '?refresh=true' : ''}`));
    await loadTrading(force);
  } catch (err) {
    $('#rt-cards').innerHTML = `<div class="error">加载失败：${esc(err.message)}</div>`;
  }
}

function setupRealtimeTimer() {
  if (rtTimer) { clearInterval(rtTimer); rtTimer = null; }
  const auto = $('#rt-auto').checked;
  const seconds = parseInt($('#rt-interval').value, 10) || 60;
  // 1s/3s 说明：K 线 5 分钟才换根，高频刷新只更新最新价
  const note = $('#rt-rate-note');
  if (seconds <= 5) {
    note.innerHTML = `<strong>${seconds} 秒刷新说明</strong>
      <span>5 分钟 K 线每 5 分钟才换一根，此时高频刷新更新的只是<strong>最新成交价</strong>，
      VWAP、关键位、偏离度等分析在换根前基本不变。盘前成交量为 0 时 VWAP 不可用。</span>`;
    note.hidden = false;
  } else {
    note.hidden = true;
  }
  if (auto) rtTimer = setInterval(() => loadRealtime(false), seconds * 1000);
}

/* ───────── 半导体/存储专项 ───────── */

function candlestickChart(k, levels) {
  if (!k || !k.bars || k.bars.length < 2) {
    return '<div class="empty">K 线数据不足</div>';
  }
  const W = 760, H = 310;
  const padL = 8, padR = 56;
  const priceTop = 12, priceBottom = 196;
  const volTop = 212, volBottom = 268;
  const n = k.bars.length;
  const step = (W - padL - padR) / n;
  const bw = Math.max(1.5, Math.min(7, step * 0.68));

  const allPrices = [];
  for (const b of k.bars) allPrices.push(b[1], b[2]);
  for (const key of ['ma5', 'ma20', 'ma60']) {
    for (const v of (k.ma[key] || [])) if (v !== null && v !== undefined) allPrices.push(v);
  }
  if (levels) {
    if (levels.support) allPrices.push(levels.support);
    if (levels.resistance) allPrices.push(levels.resistance);
  }
  let min = Math.min(...allPrices), max = Math.max(...allPrices);
  const span = (max - min) || 1;
  min -= span * 0.04; max += span * 0.04;
  const y = (v) => priceBottom - (v - min) / (max - min) * (priceBottom - priceTop);

  const maxVol = Math.max(...k.volume, 1);
  const vy = (v) => volBottom - (v / maxVol) * (volBottom - volTop);

  const parts = [];
  // 水平网格与价格刻度
  for (let i = 0; i <= 4; i++) {
    const v = min + (max - min) * i / 4;
    const yy = y(v);
    parts.push(`<line x1="${padL}" y1="${yy.toFixed(1)}" x2="${W - padR}" y2="${yy.toFixed(1)}"
      stroke="var(--border)" stroke-width="0.5"/>`);
    parts.push(`<text x="${W - padR + 5}" y="${(yy + 3.5).toFixed(1)}"
      font-size="10" fill="var(--text-3)">${v.toFixed(1)}</text>`);
  }
  // 成交量区基线
  parts.push(`<line x1="${padL}" y1="${volBottom}" x2="${W - padR}" y2="${volBottom}"
    stroke="var(--border)" stroke-width="0.5"/>`);

  // 蜡烛与成交量柱
  for (let i = 0; i < n; i++) {
    const [o, h, l, c] = k.bars[i];
    const cx = padL + i * step + step / 2;
    const rising = c >= o;
    const color = rising ? 'var(--up)' : 'var(--down)';
    parts.push(`<line x1="${cx.toFixed(1)}" y1="${y(h).toFixed(1)}"
      x2="${cx.toFixed(1)}" y2="${y(l).toFixed(1)}"
      stroke="${color}" stroke-width="1"/>`);
    const top = y(Math.max(o, c));
    const bottom = y(Math.min(o, c));
    parts.push(`<rect x="${(cx - bw / 2).toFixed(1)}" y="${top.toFixed(1)}"
      width="${bw.toFixed(1)}" height="${Math.max(1, bottom - top).toFixed(1)}"
      fill="${color}"/>`);
    if (k.has_volume) {
      const vv = k.volume[i] || 0;
      parts.push(`<rect x="${(cx - bw / 2).toFixed(1)}" y="${vy(vv).toFixed(1)}"
        width="${bw.toFixed(1)}" height="${Math.max(0.5, volBottom - vy(vv)).toFixed(1)}"
        fill="${color}" opacity="0.5"/>`);
    }
  }

  // 均线
  const maColors = { ma5: 'var(--viz-series-1)', ma20: 'var(--viz-series-2)', ma60: 'var(--viz-series-4)' };
  for (const key of ['ma5', 'ma20', 'ma60']) {
    const series = k.ma[key] || [];
    const pts = [];
    for (let i = 0; i < series.length && i < n; i++) {
      const v = series[i];
      if (v === null || v === undefined) continue;
      pts.push(`${(padL + i * step + step / 2).toFixed(1)},${y(v).toFixed(1)}`);
    }
    if (pts.length > 1) {
      parts.push(`<polyline points="${pts.join(' ')}" fill="none"
        stroke="${maColors[key]}" stroke-width="1.2" opacity="0.85"/>`);
    }
  }

  // 支撑阻力线
  if (levels) {
    if (levels.support) {
      const yy = y(levels.support);
      parts.push(`<line x1="${padL}" y1="${yy.toFixed(1)}" x2="${W - padR}" y2="${yy.toFixed(1)}"
        stroke="var(--down)" stroke-width="1" stroke-dasharray="4 3" opacity="0.8"/>`);
      parts.push(`<text x="${padL + 4}" y="${(yy - 3).toFixed(1)}" font-size="10"
        fill="var(--down)">支撑 ${levels.support}</text>`);
    }
    if (levels.resistance) {
      const yy = y(levels.resistance);
      parts.push(`<line x1="${padL}" y1="${yy.toFixed(1)}" x2="${W - padR}" y2="${yy.toFixed(1)}"
        stroke="var(--up)" stroke-width="1" stroke-dasharray="4 3" opacity="0.8"/>`);
      parts.push(`<text x="${padL + 4}" y="${(yy - 3).toFixed(1)}" font-size="10"
        fill="var(--up)">阻力 ${levels.resistance}</text>`);
    }
  }

  // 日期刻度
  const tickIdx = [0, Math.floor(n / 4), Math.floor(n / 2), Math.floor(n * 3 / 4), n - 1];
  for (const i of [...new Set(tickIdx)]) {
    if (i < 0 || i >= n) continue;
    const cx = padL + i * step + step / 2;
    parts.push(`<text x="${cx.toFixed(1)}" y="${H - 22}" font-size="10"
      fill="var(--text-3)" text-anchor="middle">${k.dates[i].slice(5)}</text>`);
  }

  return `<div class="chart-wrap chart-kline">
    <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img"
         aria-label="K线图，含均线、成交量与支撑阻力">
      ${parts.join('')}
    </svg>
  </div>
  <div class="k-legend">
    <span><i class="lg" style="background:var(--viz-series-1)"></i>MA5</span>
    <span><i class="lg" style="background:var(--viz-series-2)"></i>MA20</span>
    <span><i class="lg" style="background:var(--viz-series-4)"></i>MA60</span>
    <span class="muted">${k.has_volume ? '下方为成交量' : '指数无成交量'}</span>
  </div>`;
}

function renderSemisDetail(r) {
  const host = $('#semis-detail');
  if (!r || r.error) {
    host.innerHTML = `<div class="empty">${esc(r ? r.error : '未选择标的')}</div>`;
    return;
  }
  const comps = (r.components || []).map((c) => `
    <div class="comp-item">
      <span class="comp-name">${esc(c.name)}</span>
      ${barHtml(c.score)}
      <span class="comp-val ${cls(c.score)}">${signed(c.score, 0)}</span>
    </div>`).join('');
  const rel = r.relative || {};
  const relText = ['20日', '60日', '120日']
    .filter((k) => rel[k] !== null && rel[k] !== undefined)
    .map((k) => `${k} <span class="${cls(rel[k])}">${signed(rel[k], 1)}%</span>`).join('　');

  host.innerHTML = `
    <div class="semis-panel">
      <div class="semis-head">
        <div>
          <h3>${esc(r.symbol)} ${esc(r.name)}
            <span class="muted">${esc(r.english)} · ${esc(r.group)}</span></h3>
          <div class="semis-price">
            <span class="px">${r.price.toFixed(2)}</span>
            <span class="${cls(r.change_pct)}">${signed(r.change_pct, 2)}%</span>
            <span class="rating ${r.trend_score >= 25 ? 'r-up' : (r.trend_score <= -25 ? 'r-down' : 'r-mid')}">
              ${esc(r.verdict)} ${signed(r.trend_score, 1)}</span>
          </div>
        </div>
        <div class="semis-meta">
          <div>趋势阶段：<b>${esc(r.structure.phase)}</b></div>
          <div class="muted">${esc(r.structure.note)}</div>
          ${r.history_note ? `<div class="warn-line">⚠ ${esc(r.history_note)}</div>` : ''}
        </div>
      </div>
      ${candlestickChart(r.kline, r.levels)}
      <div class="semis-grid">
        <div class="semis-box">
          <h4>趋势评分构成</h4>
          ${comps}
        </div>
        <div class="semis-box">
          <h4>关键指标</h4>
          <table class="metrics">
            <tbody>
              <tr><td>RSI(14)</td><td class="num">${r.momentum.rsi14}</td></tr>
              <tr><td>20日动量</td><td class="num ${cls(r.momentum.roc20)}">${r.momentum.roc20 === null ? '—' : signed(r.momentum.roc20, 1) + '%'}</td></tr>
              <tr><td>60日动量</td><td class="num ${cls(r.momentum.roc60)}">${r.momentum.roc60 === null ? '—' : signed(r.momentum.roc60, 1) + '%'}</td></tr>
              <tr><td>年化波动</td><td class="num">${r.volatility.annualized}%</td></tr>
              <tr><td>日ATR%</td><td class="num">${r.volatility.atr_pct}%</td></tr>
              <tr><td>1年最大回撤</td><td class="num neg">${r.volatility.max_drawdown_1y}%</td></tr>
              <tr><td>支撑 / 阻力</td><td class="num">${r.levels.support ?? '—'} / ${r.levels.resistance ?? '—'}</td></tr>
              <tr><td>量比(5/20日)</td><td class="num">${r.volume.ratio_5_20 ?? '—'} ${esc(r.volume.note || '')}</td></tr>
            </tbody>
          </table>
        </div>
        <div class="semis-box">
          <h4>相对费半强弱</h4>
          <div class="rel-line">${relText || '<span class="muted">本标的即基准</span>'}</div>
          <h4 style="margin-top:12px">信号</h4>
          <ul class="points">${r.signals.map((s) => `<li>${esc(s)}</li>`).join('')}</ul>
        </div>
      </div>
    </div>`;
}

function renderSemisSummary(summary) {
  const host = $('#semis-summary');
  if (!summary || !summary.groups) { host.innerHTML = ''; return; }
  const cards = summary.groups.map((g) => `
    <div class="group-card">
      <div class="group-name">${esc(g.group)}<span class="muted"> ${g.count}个</span></div>
      <div class="group-chg ${cls(g.avg_change)}">${signed(g.avg_change, 2)}%</div>
      <div class="muted">均趋势分 <span class="${cls(g.avg_score)}">${signed(g.avg_score, 1)}</span></div>
      <div class="group-note">${esc(g.note)}</div>
    </div>`).join('');
  host.innerHTML = `<div class="group-grid">${cards}</div>
    <div class="notice notice-warn" style="margin-top:12px">
      <strong>相对排序</strong>
      <span>最强 ${esc(summary.leader.symbol)} ${esc(summary.leader.name)}
        (${signed(summary.leader.trend_score, 1)})　
        最弱 ${esc(summary.laggard.symbol)} ${esc(summary.laggard.name)}
        (${signed(summary.laggard.trend_score, 1)})</span>
    </div>`;
}

function renderSemisTable(results, order, selected) {
  const host = $('#semis-table');
  const rows = results.map((r) => {
    if (r.error) {
      return `<tr><td><b>${esc(r.symbol)}</b></td><td>${esc(r.name)}</td>
        <td colspan="6" class="error">${esc(r.error)}</td></tr>`;
    }
    const rel = (r.relative || {})['60日'];
    return `<tr class="${r.symbol === selected ? 'sel' : ''}" data-sym="${esc(r.symbol)}">
      <td><b>${esc(r.symbol)}</b></td>
      <td>${esc(r.name)}</td>
      <td class="num">${r.price.toFixed(2)}</td>
      <td class="num"><span class="${cls(r.change_pct)}">${signed(r.change_pct, 2)}%</span></td>
      <td class="num"><span class="${cls(r.trend_score)}">${signed(r.trend_score, 1)}</span></td>
      <td>${esc(r.structure.phase)}</td>
      <td class="num">${rel === null || rel === undefined ? '—' : `<span class="${cls(rel)}">${signed(rel, 1)}%</span>`}</td>
      <td class="num">${r.levels.support ?? '—'} / ${r.levels.resistance ?? '—'}</td>
    </tr>`;
  }).join('');
  host.innerHTML = `<div class="block">
    <h3>全部标的（点击查看 K 线）</h3>
    <table class="metrics semis-table">
      <thead><tr><th>代码</th><th>名称</th><th style="text-align:right">现价</th>
        <th style="text-align:right">涨跌</th><th style="text-align:right">趋势分</th>
        <th>趋势阶段</th><th style="text-align:right">60日vs费半</th>
        <th style="text-align:right">支撑/阻力</th></tr></thead>
      <tbody>${rows}</tbody>
    </table></div>`;
  host.querySelectorAll('tr[data-sym]').forEach((tr) => {
    tr.addEventListener('click', () => {
      const sym = tr.dataset.sym;
      const found = state.semis.find((x) => x.symbol === sym);
      if (found) {
        renderSemisDetail(found);
        renderSemisTable(state.semis, state.semisOrder, sym);
        $('#semis-detail').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
      }
    });
  });
}

async function loadSemis(refresh) {
  showLoading('分析半导体与存储板块');
  try {
    const data = await api(`/api/semis${refresh ? '?refresh=true' : ''}`);
    state.semis = data.results;
    state.semisOrder = data.group_order;
    renderSemisSummary(data.summary);
    const preferred = ['NVDA', 'MU', 'SNDK', 'AMD'];
    const pick = preferred.find((p) => state.semis.some((r) => r.symbol === p && !r.error));
    const first = state.semis.find((r) => !r.error);
    const chosen = state.semis.find((r) => r.symbol === pick) || first;
    renderSemisDetail(chosen);
    renderSemisTable(state.semis, data.group_order, chosen ? chosen.symbol : '');
  } catch (err) {
    $('#semis-table').innerHTML = `<div class="error">加载失败：${esc(err.message)}</div>`;
  } finally {
    hideLoading();
  }
}

/* ───────── 有效性页 ───────── */

function renderValidation(v) {
  const host = $('#validation-body');
  if (!v || v.symbols === undefined) {
    host.innerHTML = '<div class="empty">样本不足，无法检验评分有效性。</div>';
    return;
  }
  const good = v.valid === true;
  const rows = (v.labels || []).map((label, i) => `
    <div class="val-row">
      <span>${esc(label)}</span>
      ${barHtml(v.avg_returns[i] * 100 * 8)}
      <span class="num">${pct(v.win_rates[i], 1)}</span>
      <span class="num ${cls(v.avg_returns[i])}">${signed(v.avg_returns[i] * 100, 2)}%</span>
    </div>`).join('');

  host.innerHTML = `
    <div class="verdict ${good ? 'v-good' : 'v-bad'}">
      <strong>评分有效性：${good ? '通过' : '未通过'}</strong><br>
      ${esc(v.conclusion || '')}
    </div>
    <div class="notice notice-warn">
      <strong>为什么这页重要</strong>
      <span>如果评分没有预测力，高分就不代表会涨。这一页用 ${v.symbols} 个标的、
      ${v.total_samples} 个历史样本检验「评分档位 → 后续收益」是否单调。
      检验不通过时，评分只能当状态描述，不能当买卖信号。</span>
    </div>
    <div class="block">
      <h3>分档表现（${esc(v.horizon)} 日持有期）</h3>
      <div class="val-buckets">
        <div class="val-row" style="background:transparent;border:none;font-size:12px;color:var(--text-3)">
          <span>档位</span><span></span><span class="num">胜率</span><span class="num">均收益</span>
        </div>
        ${rows}
      </div>
      <p class="muted">秩相关（档位序号 vs 收益）：${v.spearman_return ?? '—'}
        （期望为负，即档位越强收益越高；接近 0 或为正说明无预测力或呈均值回归）</p>
      <p class="muted">收益最高档：${esc(v.best_bucket || '—')}　最低档：${esc(v.worst_bucket || '—')}</p>
    </div>`;
}

/* ───────── 宏观页 ───────── */

function renderMacro() {
  const host = $('#macro-body');
  if (!state.macro.length) {
    host.innerHTML = '<div class="empty">无宏观数据。</div>';
    return;
  }
  host.innerHTML = state.macro.map((m) => `
    <div class="macro-card">
      <h3>${esc(m.label)}</h3>
      <div class="macro-value">${m.latest}</div>
      <div class="macro-meta">20日变化
        <span class="${cls(m.change_20d)}">${m.change_20d === null ? '—' : signed(m.change_20d * 100, 2) + '%'}</span>
        · 1年分位 ${pct(m.percentile_1y, 0)}</div>
      <div class="pct-bar"><span class="pct-fill" style="width:${(m.percentile_1y * 100).toFixed(0)}%"></span></div>
      <div class="macro-note">${esc(m.note)}</div>
    </div>`).join('');
}

/* ───────── 加载与事件 ───────── */

async function loadOverview(refresh) {
  showLoading(refresh ? '重新拉取行情（可能较慢）' : '分析自选股池');
  try {
    const data = await api(`/api/overview${refresh ? '?refresh=true' : ''}`);
    state.cards = data.cards;
    state.macro = data.macro;
    const stamp = new Date(data.generated_at).toLocaleString('zh-CN', { hour12: false });
    $('#stamp').textContent = `更新于 ${stamp}`;
    renderCards();
    renderMacro();
  } catch (err) {
    $('#cards').innerHTML = `<div class="error">加载失败：${esc(err.message)}</div>`;
  } finally {
    hideLoading();
  }
}

async function loadValidation(refresh) {
  showLoading('回测检验评分有效性');
  try {
    renderValidation(await api(`/api/validation${refresh ? '?refresh=true' : ''}`));
  } catch (err) {
    $('#validation-body').innerHTML = `<div class="error">加载失败：${esc(err.message)}</div>`;
  } finally {
    hideLoading();
  }
}

function switchView(name) {
  document.querySelectorAll('.tab').forEach((t) =>
    t.classList.toggle('active', t.dataset.view === name));
  document.querySelectorAll('.view').forEach((v) =>
    v.classList.toggle('active', v.id === `view-${name}`));
  if (name === 'validation') loadValidation(false);
  if (name === 'semis' && !state.semis.length) loadSemis(false);
  if (name === 'realtime') { loadRealtime(false); setupRealtimeTimer(); }
  else if (rtTimer) { clearInterval(rtTimer); rtTimer = null; }
}

async function init() {
  try {
    state.config = await api('/api/config');
    if (state.config.color_scheme === 'us') document.body.classList.add('scheme-us');
  } catch (_) {}
  await loadOverview(false);
}

document.querySelectorAll('.tab').forEach((tab) =>
  tab.addEventListener('click', () => switchView(tab.dataset.view)));
$('#refresh').addEventListener('click', async () => {
  const active = document.querySelector('.tab.active').dataset.view;
  if (active === 'semis') { await loadSemis(true); return; }
  if (active === 'realtime') { await loadRealtime(true); return; }
  await loadOverview(true);
  if (active === 'validation') await loadValidation(true);
});
$('#rt-refresh').addEventListener('click', () => loadRealtime(true));
$('#rt-auto').addEventListener('change', setupRealtimeTimer);
$('#rt-interval').addEventListener('change', setupRealtimeTimer);
$('#reload').addEventListener('click', async () => {
  await fetch('/api/reload', { method: 'POST' });
  await init();
});
document.querySelectorAll('[data-close]').forEach((node) =>
  node.addEventListener('click', closeDrawer));
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeDrawer(); });

init();
