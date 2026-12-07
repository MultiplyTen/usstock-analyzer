/* 美股多维分析终端前端逻辑 */
'use strict';

const state = {
  cards: [],
  macro: [],
  config: null,
  current: null,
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
  await loadOverview(true);
  if (active === 'validation') await loadValidation(true);
});
$('#reload').addEventListener('click', async () => {
  await fetch('/api/reload', { method: 'POST' });
  await init();
});
document.querySelectorAll('[data-close]').forEach((node) =>
  node.addEventListener('click', closeDrawer));
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeDrawer(); });

init();
