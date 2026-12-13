// ==UserScript==
// @name         RoyaleAPI 历史对局自动抓取
// @namespace    leyan.cr
// @version      1.0
// @description  在 RoyaleAPI 玩家历史页逐页抓取 replay 下牌数据（时间、卡牌、坐标），每 50 场自动下载一个 JSON
// @match        https://royaleapi.com/player/*/battles/history*
// @grant        none
// @run-at       document-idle
// ==/UserScript==

(function () {
  'use strict';

  // ===== 可调参数 =====
  const TARGET = 200;          // 本轮最多抓多少场（右下角面板里也能改）
  const BATCH = 50;            // 每多少场下载一个文件
  const REPLAY_GAP = [3500, 7000];   // 两次 replay 请求之间的随机间隔（毫秒）
  const PAGE_GAP = [6000, 12000];    // 翻页前的随机等待（毫秒）

  const COLS = 'ABCDEFGHIJKLMNOPQR';
  const LS = {
    get: (k, d) => { try { const v = localStorage.getItem(k); return v === null ? d : JSON.parse(v); } catch (e) { return d; } },
    set: (k, v) => { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) { log('localStorage 写入失败: ' + e); } },
  };
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const rand = ([a, b]) => a + Math.random() * (b - a);
  const player = location.pathname.split('/')[2];
  const params = new URLSearchParams(location.search);
  const battleType = params.get('battle_type') || 'all';

  // ===== 面板 =====
  const box = document.createElement('div');
  box.style.cssText = 'position:fixed;right:12px;bottom:12px;z-index:99999;background:#1b1c1d;color:#eee;font:12px/1.5 sans-serif;padding:10px 12px;border-radius:8px;width:260px;box-shadow:0 2px 10px rgba(0,0,0,.4)';
  box.innerHTML = `<b>CR 抓取</b> <span id="crs_state"></span>
    <div>目标场数 <input id="crs_target" type="number" style="width:60px"></div>
    <div id="crs_info"></div><div id="crs_log" style="color:#aaa;max-height:80px;overflow:auto"></div>
    <button id="crs_start">开始</button> <button id="crs_stop">停止</button>
    <button id="crs_save">立即下载</button> <button id="crs_reset">清空</button>`;
  document.body.appendChild(box);
  const $ = id => box.querySelector('#' + id);
  $('crs_target').value = LS.get('cr_target', TARGET);
  function log(m) { const d = document.createElement('div'); d.textContent = new Date().toLocaleTimeString() + ' ' + m; $('crs_log').prepend(d); }
  function refresh() {
    $('crs_state').textContent = LS.get('cr_run', false) ? '● 运行中' : '○ 已停止';
    $('crs_info').textContent = `已抓 ${LS.get('cr_total', 0)} 场 · 未下载 ${LS.get('cr_buf', []).length} 场 · 已存 ${LS.get('cr_part', 0)} 个文件`;
  }

  function save() {
    const buf = LS.get('cr_buf', []);
    if (!buf.length) return;
    const part = LS.get('cr_part', 0) + 1;
    const a = document.createElement('a');
    a.href = URL.createObjectURL(new Blob([JSON.stringify(buf, null, 1)], { type: 'application/json' }));
    a.download = `${battleType}_${player}_part${String(part).padStart(2, '0')}.json`;
    document.body.appendChild(a); a.click(); a.remove();
    LS.set('cr_part', part); LS.set('cr_buf', []);
    log(`已下载 part${part}（${buf.length} 场）`);
  }

  $('crs_start').onclick = () => { LS.set('cr_target', +$('crs_target').value || TARGET); LS.set('cr_run', true); refresh(); run(); };
  $('crs_stop').onclick = () => { LS.set('cr_run', false); refresh(); log('已停止'); };
  $('crs_save').onclick = () => { save(); refresh(); };
  $('crs_reset').onclick = () => {
    if (LS.get('cr_buf', []).length) { log('还有未下载的数据，先点"立即下载"'); return; }
    ['cr_total', 'cr_part', 'cr_seen', 'cr_buf'].forEach(k => localStorage.removeItem(k)); refresh(); log('已清空记录');
  };
  refresh();

  // ===== 抓取当前页 =====
  const deckOf = seg => seg ? [...seg.querySelectorAll('img.deck_card')]
    .map(i => ([...i.classList].find(c => c.startsWith('deck_card_key_')) || '').replace('deck_card_key_', '')) : [];

  let running = false;
  async function run() {
    if (running || !LS.get('cr_run', false)) return;
    running = true;
    const target = LS.get('cr_target', TARGET);
    const seen = new Set(LS.get('cr_seen', []));

    const rows = [...document.querySelectorAll('.battle_list_battle')];
    if (!rows.length) { LS.set('cr_run', false); refresh(); log('本页没有对局（可能是验证页或已到底），已停止'); save(); running = false; return; }

    const items = rows.map(el => {
      const b = el.querySelector('.replay_button'); if (!b) return null;
      const s = el.querySelectorAll('.team-segment');
      return { tag: b.dataset.replay, time: +b.dataset.index, team: b.dataset.teamTags, opp: b.dataset.opponentTags,
        tc: +b.dataset.teamCrowns, oc: +b.dataset.opponentCrowns, team_deck: deckOf(s[0]), opp_deck: deckOf(s[1]) };
    }).filter(Boolean);
    const nextM = [...document.querySelectorAll('.pagination a')].map(a => (a.getAttribute('href') || '').match(/before=(\d+)/)).find(Boolean);

    for (const b of items) {
      if (!LS.get('cr_run', false)) { running = false; return; }
      if (LS.get('cr_total', 0) >= target) break;
      if (seen.has(b.tag)) continue;
      const q = new URLSearchParams({ tag: b.tag, team_tags: b.team, opponent_tags: b.opp, team_crowns: b.tc,
        opponent_crowns: b.oc, referrer_path: location.href });
      const r = await fetch('/data/replay?' + q);
      if (r.status === 429) { log('429 被限流，暂停 5 分钟'); await sleep(300000); continue; }
      if (r.status !== 200) { log('replay 请求失败 ' + r.status + '，已停止'); LS.set('cr_run', false); refresh(); running = false; return; }
      let ev = [], pl = [];
      try {
        const j = await r.json();
        const d = new DOMParser().parseFromString(j.html || '', 'text/html');
        pl = [...d.querySelectorAll('.stats h5.header')].map(h => h.textContent.trim());
        ev = [...d.querySelectorAll('.replay_map .markers .marker')].map(m => {
          const s = m.dataset, x = s.x === 'None' ? null : +s.x, y = s.y === 'None' ? null : +s.y, ab = s.c === '_invalid';
          return { side: s.s === 't' ? 'team' : 'opponent', card: ab ? null : s.c, is_ability: ab, t_tick: +s.t, t_sec: +s.t / 20,
            x, y, col: x == null ? null : COLS[Math.floor(x / 1000)], row: y == null ? null : 32 - Math.floor(y / 1000) };
        });
      } catch (e) { log('解析失败 ' + b.tag); }

      const buf = LS.get('cr_buf', []);
      buf.push({ battle_tag: b.tag, battle_time_unix: b.time, battle_time_utc: new Date(b.time * 1000).toISOString(),
        battle_type: battleType, team_tag: b.team, opponent_tag: b.opp, team_name: pl[0] || null, opponent_name: pl[1] || null,
        team_crowns: b.tc, opponent_crowns: b.oc, winner: b.tc > b.oc ? 'team' : b.tc < b.oc ? 'opponent' : 'draw',
        team_deck: b.team_deck, opponent_deck: b.opp_deck, replay_ok: ev.length > 0, events: ev });
      LS.set('cr_buf', buf);
      seen.add(b.tag); LS.set('cr_seen', [...seen]);
      LS.set('cr_total', LS.get('cr_total', 0) + 1);
      if (buf.length >= BATCH) save();
      refresh();
      await sleep(rand(REPLAY_GAP));
    }

    if (LS.get('cr_total', 0) >= target || !nextM) {
      save(); LS.set('cr_run', false); refresh();
      log(nextM ? `已达到目标 ${target} 场，完成` : '已经到最早一页，完成');
      running = false; return;
    }
    const wait = rand(PAGE_GAP);
    log(`本页完成，${Math.round(wait / 1000)} 秒后翻页`);
    await sleep(wait);
    if (!LS.get('cr_run', false)) { running = false; return; }
    params.set('before', nextM[1]);
    location.href = location.pathname + '?' + params.toString();
  }

  run();
})();
