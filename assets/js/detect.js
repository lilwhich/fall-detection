/* ============================================================================
   detect.js · 视频检测工作台
   视频库 / 上传 / 扫描 / 删除 / 双画面同步 / 时间轴 / 事件日志 / 三模式切换
   全部对接现有接口：api/videos api/process api/infer api/job api/scan
   api/delete api/upload api/models
   ========================================================================== */
(function (global) {
  "use strict";

  var FX = global.FX, S = FX.state;

  var SEG_COLOR = {
    "站立/行走": "#2f9e6b",
    "静止": "#7b8ea3",
    "倾斜": "#d9a017",
    "下坠": "#e8842c",
    "倒地": "#d63939"
  };
  var MODE_LABEL = { rule: "规则系统", mlp: "MLP", tcn: "TCN" };
  var CLASS_NAME = ["正常活动", "跌倒", "主动躺下"];
  var CLASS_COLOR = ["var(--fx-ok)", "var(--fx-fall)", "var(--fx-warn)"];

  var elVideo = null, elFeature = null;

  /* ---------------------------------------------------------- 视频库 */
  function renderLib() {
    var box = FX.$("tabs");
    if (!box) return;
    var count = FX.$("navVideoCount");
    if (count) count.textContent = String(S.LIST.length);

    if (!S.LIST.length) {
      box.innerHTML = '<div class="fx-empty">视频库为空<br><span style="font-size:11.5px">点「添加视频」上传，或把文件拖进窗口</span></div>';
      return;
    }
    box.innerHTML = "";
    S.LIST.forEach(function (f) {
      var b = document.createElement("button");
      b.className = "fx-videoitem" + (f.id === S.cur ? " on" : "");
      b.dataset.id = f.id;
      var badge = f.fall_count > 0
        ? '<span class="fx-badge is-fall"><i class="fx-dot"></i>' + f.fall_count + " 次</span>"
        : '<span class="fx-badge is-ok">无事件</span>';
      b.innerHTML =
        '<svg class="fx-ico fx-ico-sm" style="color:var(--fx-ink-3)"><use href="#i-detect"/></svg>' +
        '<span class="fx-vi-name">' + FX.esc(f.id) + "</span>" +
        '<span class="fx-vi-meta">' + badge +
        '<span class="fx-vi-del" role="button" title="移除该视频及其生成文件" data-del="' + FX.esc(f.id) + '">' +
        '<svg class="fx-ico fx-ico-sm"><use href="#i-x"/></svg></span></span>';
      b.addEventListener("click", function (e) {
        var del = e.target.closest("[data-del]");
        if (del) { e.stopPropagation(); removeVideo(del.dataset.del); return; }
        select(f.id);
      });
      box.appendChild(b);
    });
  }

  async function loadList(autoSelect) {
    try {
      var j = await FX.api("api/videos");
      S.LIST = j.videos || [];
      renderLib();
      if (!S.LIST.length) { clearAll(); return; }
      if (autoSelect && !S.LIST.some(function (v) { return v.id === S.cur; })) {
        await select(S.LIST[0].id);
      }
      if (FX.currentPage === "overview" && FX.pages) FX.pages.loadOverview();
    } catch (e) {
      FX.toast("读取视频列表失败：" + e.message, "err");
    }
  }

  function clearAll() {
    S.data = null; S.frames = []; S.dur = 1; S.cur = null;
    if (elVideo) { elVideo.removeAttribute("src"); elVideo.load(); }
    if (elFeature) { elFeature.removeAttribute("src"); elFeature.load(); }
    var empty = FX.$("videoEmpty");
    if (empty) empty.style.display = "";
    FX.$("tl").querySelectorAll(".fx-seg,.fx-evmark").forEach(function (e) { e.remove(); });
    FX.$("dur").textContent = "—";
    FX.$("st").textContent = "—";
    FX.$("st").style.color = "var(--fx-idle)";
    FX.$("cnt").textContent = "0";
    FX.$("monName").textContent = "未选择";
    FX.$("monSpec").textContent = "—";
    FX.$("meta").textContent = "";
    FX.$("tlHint").textContent = "—";
    FX.$("evlist").innerHTML = "";
    FX.$("badge").innerHTML = "";
    FX.$("log").innerHTML = '<tr><td colspan="4" class="fx-empty">选择视频后显示逐帧动作分段与跌倒事件</td></tr>';
    if (FX.charts) FX.charts.clear();
  }

  async function select(id) {
    S.cur = id;
    renderLib();
    try {
      var r = await fetch("output/demo/" + encodeURIComponent(id) + ".json", { cache: "no-store" });
      if (!r.ok) throw new Error("缺少该视频的处理结果（HTTP " + r.status + "）");
      S.data = await r.json();
    } catch (e) {
      FX.toast("加载视频数据失败：" + e.message, "err", id);
      return;
    }
    S.frames = S.data.trace || [];
    S.dur = S.data.duration || 1;

    if (elVideo) {
      elVideo.src = S.data.video;
      elVideo.poster = S.data.poster || "";
      elVideo.load();
      try { elVideo.currentTime = 0; } catch (e) {}
    }
    var empty = FX.$("videoEmpty");
    if (empty) empty.style.display = "none";

    setView();
    renderTimeline();
    renderLog();
    renderVerdict();
    updateModePanel();

    FX.$("monName").textContent = id;
    FX.$("monSpec").textContent = (S.data.w || "?") + "×" + (S.data.h || "?") + " · " +
      (S.data.fps || "?") + "fps · " + (S.data.frames || S.frames.length) + " 帧";
    FX.$("dur").textContent = S.dur.toFixed(2) + " s";
    FX.$("meta").textContent = ((S.data.meta && S.data.meta.codec) || "h264") + " · " +
      (S.data.meta && S.data.meta.skel_frames ? S.data.meta.skel_frames + " 帧骨架" : "骨架已提取");
    var evs = (S.data.events || []).length, segs = (S.data.segments || []).length;
    FX.$("tlHint").textContent = segs + " 段动作 · " + evs + " 个跌倒事件";

    if (elVideo) elVideo.play().catch(function () {});
    if (FX.charts) FX.charts.renderAll();
    var now = elVideo ? elVideo.currentTime || 0 : 0;
    updateProbs(now);
    tickOnce();
  }

  async function removeVideo(id) {
    if (!global.confirm("移除「" + id + "」？\n会同时删除该视频与其生成的特征视频、数据文件。")) return;
    try {
      await FX.post("api/delete", { name: id });
      FX.toast("已移除 " + id, "ok");
    } catch (e) {
      FX.toast("移除失败：" + e.message, "err");
      return;
    }
    if (S.cur === id) S.cur = null;
    await loadList(true);
  }

  /* ---------------------------------------------------------- 双画面 */
  function viewUrl() {
    if (!S.data) return "";
    return S.view === "sidebyside"
      ? (S.data.sidebyside || "")
      : (S.data.feature || S.data.sidebyside || "");
  }

  function setView() {
    if (!elFeature) return;
    var url = viewUrl();
    var empty = FX.$("vfEmpty");
    if (!url) {
      elFeature.removeAttribute("src");
      elFeature.load();
      if (empty) empty.style.display = "";
      return;
    }
    if (empty) empty.style.display = "none";
    var t = elVideo ? elVideo.currentTime || 0 : 0;
    elFeature.poster = S.view === "feature" ? (S.data.feature_poster || "") : "";
    elFeature.src = url;
    elFeature.load();
    try { elFeature.currentTime = t; } catch (e) {}
    elFeature.play().catch(function () {});
  }

  function syncFeature() {
    if (!elFeature || !elFeature.src || !elVideo) return;
    if (Math.abs((elFeature.currentTime || 0) - (elVideo.currentTime || 0)) > 0.10) {
      try { elFeature.currentTime = elVideo.currentTime; } catch (e) {}
    }
  }

  function bindPlayers() {
    elVideo = FX.$("v");
    elFeature = FX.$("vf");
    if (!elVideo) return;

    elVideo.addEventListener("play", function () { if (elFeature && elFeature.src) elFeature.play().catch(function () {}); });
    elVideo.addEventListener("pause", function () { if (elFeature && elFeature.src) elFeature.pause(); });
    elVideo.addEventListener("seeking", syncFeature);
    elVideo.addEventListener("timeupdate", syncFeature);
    elVideo.addEventListener("ratechange", function () {
      if (elFeature && elFeature.src) elFeature.playbackRate = elVideo.playbackRate;
    });
    elVideo.addEventListener("loadedmetadata", function () {
      if (elVideo.currentTime < 0.02) { try { elVideo.currentTime = 0.04; } catch (e) {} }
      updatePlayBtn();
    });
    elVideo.addEventListener("play", updatePlayBtn);
    elVideo.addEventListener("pause", updatePlayBtn);
    elFeature.addEventListener("loadedmetadata", function () {
      syncFeature();
      if (elVideo && !elVideo.paused) elFeature.play().catch(function () {});
    });

    var btn = FX.$("playPause");
    if (btn) btn.addEventListener("click", function () {
      if (!elVideo || !elVideo.src) return;
      if (elVideo.paused) elVideo.play().catch(function () {}); else elVideo.pause();
    });
    var prev = FX.$("prevEv"), next = FX.$("nextEv");
    if (prev) prev.addEventListener("click", function () { jumpEvent(-1); });
    if (next) next.addEventListener("click", function () { jumpEvent(1); });

    FX.$$("#modes button").forEach(function (b) {
      b.addEventListener("click", function () {
        FX.$$("#modes button").forEach(function (x) { x.classList.remove("on"); });
        b.classList.add("on");
        S.view = b.dataset.m;
        setView();
      });
    });
  }

  function updatePlayBtn() {
    var t = FX.$("playPauseText");
    if (!t || !elVideo) return;
    t.textContent = elVideo.paused ? "播放" : "暂停";
  }

  /* ---------------------------------------------------------- 时间轴 */
  function renderTimeline() {
    var tl = FX.$("tl");
    if (!tl || !S.data) return;
    tl.querySelectorAll(".fx-seg,.fx-evmark").forEach(function (e) { e.remove(); });
    (S.data.segments || []).forEach(function (s) {
      var d = document.createElement("div");
      d.className = "fx-seg";
      d.style.left = (s.start / S.dur * 100) + "%";
      d.style.width = Math.max(0.6, (s.end - s.start) / S.dur * 100) + "%";
      d.style.background = SEG_COLOR[s.label] || "#64748b";
      if ((s.end - s.start) > 0.42) d.textContent = s.label;
      d.title = s.label + " " + s.start.toFixed(2) + "–" + s.end.toFixed(2) + " s";
      d.addEventListener("click", function (e) {
        e.stopPropagation();
        seek((s.start + s.end) / 2);
      });
      tl.appendChild(d);
    });
    (S.data.events || []).forEach(function (e) {
      var m = document.createElement("div");
      m.className = "fx-evmark";
      m.style.left = (e.t / S.dur * 100) + "%";
      m.title = "跌倒事件 " + e.t.toFixed(2) + " s（" + (e.route || "") + " 路）";
      tl.appendChild(m);
    });
    tl.onclick = function (e) {
      var r = tl.getBoundingClientRect();
      seek((e.clientX - r.left) / r.width * S.dur);
    };
  }

  function seek(t) {
    if (!elVideo || !elVideo.src) return;
    var tt = Math.max(0, Math.min(S.dur - 0.02, t));
    try {
      elVideo.currentTime = tt;
      if (elFeature && elFeature.src) elFeature.currentTime = tt;
    } catch (e) {}
    tickOnce();
  }

  function eventTimes() {
    if (!S.data) return [];
    if (S.MODE === "rule") return (S.data.events || []).map(function (e) { return e.t; });
    var r = dlOf(S.MODE);
    return r && r.events ? r.events.map(function (e) { return e.t_start; }) : [];
  }

  function jumpEvent(dir) {
    var ts = eventTimes().slice().sort(function (a, b) { return a - b; });
    if (!ts.length) { FX.toast("当前算法在该视频上没有报警事件", "info"); return; }
    var now = elVideo ? elVideo.currentTime || 0 : 0;
    var target = null;
    if (dir > 0) {
      for (var i = 0; i < ts.length; i++) if (ts[i] > now + 0.05) { target = ts[i]; break; }
      if (target === null) target = ts[0];
    } else {
      for (var k = ts.length - 1; k >= 0; k--) if (ts[k] < now - 0.05) { target = ts[k]; break; }
      if (target === null) target = ts[ts.length - 1];
    }
    // +0.1s：直接停在报警起点会看到"还没倒下"的那一帧，偏移后画面落在跌倒过程内
    seek(target + 0.1);
  }

  /* ---------------------------------------------------------- 事件日志 */
  function renderLog() {
    var tb = FX.$("log");
    if (!tb || !S.data) return;
    var rows = [];
    (S.data.segments || []).forEach(function (s) {
      rows.push({
        t: s.start, kind: "seg", label: s.label,
        detail: s.label + " 段 " + s.start.toFixed(2) + "–" + s.end.toFixed(2) + " s",
        route: "—"
      });
    });
    (S.data.events || []).forEach(function (e) {
      rows.push({
        t: e.t, kind: "fall", label: "跌倒",
        detail: (e.detail || "") + "；" + (e.evidence || "") +
          (e.gate_note ? '；<span style="color:var(--fx-ok)">' + FX.esc(e.gate_note) + "</span>" : ""),
        route: e.route
      });
    });
    (S.data.rejected || []).forEach(function (e) {
      rows.push({
        t: e.t, kind: "reject", label: "疑似倒地",
        detail: (e.detail || "") + "；" + (e.evidence || "") +
          '；<span style="color:var(--fx-warn)">能量门控否决（' + FX.esc(e.gate_note || "无证据") + "）</span>",
        route: e.route
      });
    });
    rows.sort(function (a, b) { return a.t - b.t; });
    if (!rows.length) {
      tb.innerHTML = '<tr><td colspan="4" class="fx-empty">该视频没有动作分段数据</td></tr>';
      return;
    }
    tb.innerHTML = rows.map(function (r) {
      var badge = r.kind === "fall"
        ? '<span class="fx-badge is-fall">跌倒</span>'
        : r.kind === "reject"
          ? '<span class="fx-badge is-warn">疑似倒地</span>'
          : '<span class="fx-badge is-line">' + FX.esc(r.label) + "</span>";
      return '<tr class="is-clickable" data-t="' + r.t + '">' +
        '<td class="is-num">' + r.t.toFixed(2) + " s</td>" +
        "<td>" + badge + "</td>" +
        '<td class="is-muted" style="font-size:11.5px">' + r.detail + "</td>" +
        '<td><span class="fx-badge is-line">' + FX.esc(r.route) + "</span></td></tr>";
    }).join("");
    FX.$$("#log tr[data-t]").forEach(function (tr) {
      tr.addEventListener("click", function () { seek(parseFloat(tr.dataset.t) + 0.12); });
    });
  }

  /* ---------------------------------------------------------- 判定结果 */
  function dlOf(m) {
    if (!S.data || !S.data.dl) return null;
    return S.data.dl[m] || null;
  }

  function curCount() {
    if (S.MODE === "rule") return S.data ? S.data.fall_count : 0;
    var r = dlOf(S.MODE);
    return r && r.events ? r.events.length : 0;
  }

  function renderVerdict() {
    var cnt = FX.$("cnt"), list = FX.$("evlist");
    if (!list) return;
    if (!S.data) { cnt.textContent = "0"; list.innerHTML = ""; return; }

    if (S.MODE !== "rule") {
      var r = dlOf(S.MODE);
      cnt.textContent = curCount();
      if (!r) {
        list.innerHTML = '<div class="fx-hint">该视频尚未运行 ' + MODE_LABEL[S.MODE] + " 推理</div>";
      } else if (r.error) {
        list.innerHTML = '<div class="fx-hint" style="color:var(--fx-fall)">推理失败：' + FX.esc(r.error) + "</div>";
      } else if (!r.events || !r.events.length) {
        list.innerHTML = '<div class="fx-hint">未检出跌倒（' + r.n_windows + " 个窗口，姿态率 " +
          FX.pct(r.pose_rate, 0) + "）</div>";
      } else {
        list.innerHTML = r.events.map(function (e) {
          return '<div class="fx-ev" data-t="' + e.t_start + '">' +
            '<svg class="fx-ico fx-ico-sm" style="color:var(--fx-fall)"><use href="#i-alert"/></svg>' +
            '<span class="fx-ev-time">' + e.t_start.toFixed(2) + " s</span>" +
            '<span class="fx-hint">峰值 p=' + e.peak_prob + "</span>" +
            '<span class="fx-ev-tag">' + e.t_start.toFixed(2) + "–" + e.t_end.toFixed(2) + "s</span></div>";
        }).join("");
        bindEventClicks();
      }
      return;
    }

    cnt.textContent = S.data.fall_count;
    var evs = S.data.events || [], rej = S.data.rejected || [];
    if (!evs.length && !rej.length) {
      list.innerHTML = '<div class="fx-hint">未检出跌倒（' + (S.data.segments || []).length + " 段动作均为正常活动）</div>";
      return;
    }
    var html = evs.map(function (e) {
      return '<div class="fx-ev" data-t="' + e.t + '">' +
        '<svg class="fx-ico fx-ico-sm" style="color:var(--fx-fall)"><use href="#i-alert"/></svg>' +
        '<span class="fx-ev-time">' + e.t.toFixed(2) + " s</span>" +
        '<span class="fx-hint">' + FX.esc(e.detail || "") + "</span>" +
        '<span class="fx-ev-tag">' + FX.esc(e.route || "") + " 路</span></div>";
    }).join("");
    html += rej.map(function (e) {
      return '<div class="fx-ev is-reject" data-t="' + e.t + '">' +
        '<svg class="fx-ico fx-ico-sm" style="color:var(--fx-warn)"><use href="#i-alert"/></svg>' +
        '<span class="fx-ev-time">' + e.t.toFixed(2) + " s</span>" +
        '<span class="fx-hint">能量门控否决</span>' +
        '<span class="fx-ev-tag">' + FX.esc(e.route || "") + " 路</span></div>";
    }).join("");
    list.innerHTML = html;
    bindEventClicks();
  }

  function bindEventClicks() {
    FX.$$("#evlist .fx-ev").forEach(function (d) {
      d.addEventListener("click", function () { seek(parseFloat(d.dataset.t) + 0.12); });
    });
  }

  /* ---------------------------------------------------------- 逐帧刷新 */
  function frameAt(t) {
    var frames = S.frames;
    if (!frames.length) return null;
    var lo = 0, hi = frames.length - 1, ans = frames[0];
    while (lo <= hi) {
      var m = (lo + hi) >> 1;
      if (frames[m].t <= t + 1e-6) { ans = frames[m]; lo = m + 1; } else { hi = m - 1; }
    }
    return ans;
  }

  function setMetric(name, value, max, text, warn) {
    var bar = FX.$(name[0]), val = FX.$(name[1]);
    if (bar) bar.style.width = Math.max(0, Math.min(100, (value || 0) / max * 100)) + "%";
    if (val) val.textContent = text;
    var box = FX.$(name[2]);
    if (box) box.classList.toggle("is-warn", !!warn);
  }

  function tickOnce() {
    if (!S.data || !elVideo) return;
    var t = elVideo.currentTime || 0;
    var f = frameAt(t);
    if (f) {
      FX.$("tnow").textContent = t.toFixed(2);
      var ph = FX.$("ph");
      if (ph) ph.style.left = Math.min(100, t / S.dur * 100) + "%";
      if (S.MODE === "rule") {
        FX.$("st").textContent = f.state;
        FX.$("st").style.color = SEG_COLOR[f.state] || "var(--fx-idle)";
        var isFall = f.state === "倒地" && (S.data.events || []).some(function (e) {
          return Math.abs(e.t - f.t) < 0.6;
        });
        FX.$("badge").innerHTML = isFall
          ? '<div class="fx-alert"><svg class="fx-ico fx-ico-sm"><use href="#i-alert"/></svg>跌倒事件已触发（规则系统确认）</div>'
          : "";
      }
      setMetric(["basp", "vasp", "m-asp"], f.asp || 0, 3.0,
        f.asp != null ? f.asp.toFixed(2) : "—", (f.asp || 0) > 1.25);
      setMetric(["bhip", "vhip", "m-hip"], f.hip || 0, 1.0,
        f.hip != null ? f.hip.toFixed(3) : "—", false);
      setMetric(["bang", "vang", "m-ang"], f.ang || 0, 90,
        f.ang != null ? f.ang.toFixed(1) + "°" : "—", (f.ang || 0) > 45);
      setMetric(["ben", "ven", "m-en"], f.energy || 0, 1.2,
        f.energy != null ? f.energy.toFixed(2) : "—", (f.energy || 0) >= 0.5);
    }
    updateProbs(t);
    if (FX.charts) FX.charts.setCursor(t);
  }

  function loop() {
    tickOnce();
    requestAnimationFrame(loop);
  }

  /* ---------------------------------------------------------- 概率 */
  function updateProbs(t) {
    var r = S.MODE === "rule" ? null : dlOf(S.MODE);
    var ids = [["pn", "pnv"], ["pl", "plv"], ["pf", "pfv"]];
    var box = FX.$("probs");
    if (!r || !r.probs || !r.probs.length) {
      ids.forEach(function (p) {
        var b = FX.$(p[0]), v = FX.$(p[1]);
        if (b) b.style.width = "0%";
        if (v) v.textContent = "—";
      });
      if (box) { box.classList.add("is-off"); box.style.opacity = ".38"; }
      if (FX.$("stSource")) FX.$("stSource").textContent = S.MODE === "rule" ? "规则系统" : MODE_LABEL[S.MODE] + "（未运行）";
      return;
    }
    if (box) { box.classList.remove("is-off"); box.style.opacity = "1"; }
    if (FX.$("stSource")) FX.$("stSource").textContent = MODE_LABEL[S.MODE] + " · 当前窗口";

    var i = windowAt(t), p = r.probs[i];
    if (!p) return;
    var set = function (bid, vid, v) {
      var b = FX.$(bid), val = FX.$(vid);
      if (b) b.style.width = (v * 100).toFixed(1) + "%";
      if (val) val.textContent = v.toFixed(3);
    };
    set("pn", "pnv", p[0]);
    set("pl", "plv", p[2]);
    set("pf", "pfv", p[1]);

    var cls = 0;
    for (var k = 1; k < 3; k++) if (p[k] > p[cls]) cls = k;
    FX.$("st").textContent = CLASS_NAME[cls];
    FX.$("st").style.color = CLASS_COLOR[cls];

    var inEv = (r.events || []).some(function (e) { return t >= e.t_start - 0.01 && t <= e.t_end + 0.01; });
    FX.$("badge").innerHTML = inEv
      ? '<div class="fx-alert"><svg class="fx-ico fx-ico-sm"><use href="#i-alert"/></svg>' +
        MODE_LABEL[S.MODE] + " 报警区间（p≥" + r.thr + "）</div>"
      : (r.warn_pose
        ? '<div class="fx-alert is-warn"><svg class="fx-ico fx-ico-sm"><use href="#i-alert"/></svg>' + FX.esc(r.warn_pose) + "</div>"
        : "");
  }

  function windowAt(t) {
    var r = dlOf(S.MODE);
    if (!r || !r.times || !r.times.length) return 0;
    var lo = 0, hi = r.times.length - 1, ans = 0;
    while (lo <= hi) {
      var m = (lo + hi) >> 1;
      if (r.times[m] <= t + 1e-6) { ans = m; lo = m + 1; } else { hi = m - 1; }
    }
    return ans;
  }

  /* ---------------------------------------------------------- 模式面板 */
  function updateModePanel() {
    var box = FX.$("modestate"), mt = FX.$("mtime"), warn = FX.$("mwarn");
    if (!box) return;
    warn.innerHTML = "";

    if (S.MODE === "rule") {
      box.innerHTML = "五级串联：形态越界 → 持续 ≥5 帧 → 因果前置 → 双路去重 → 能量门控。免训练、可解释。";
      mt.textContent = S.data
        ? "事件 " + (S.data.events || []).length + " 次 · 门控否决 " + (S.data.rejected || []).length + " 次"
        : "—";
      if (FX.$("modeBadge")) FX.$("modeBadge").textContent = "确定性判定";
      updateProbs(elVideo ? elVideo.currentTime || 0 : 0);
      if (FX.charts) FX.charts.renderProb();
      return;
    }

    if (FX.$("modeBadge")) FX.$("modeBadge").textContent = "五折集成";
    if (!S.data) { box.textContent = "先选择或上传一段视频"; return; }
    var r = dlOf(S.MODE);
    if (!r) {
      box.innerHTML = MODE_LABEL[S.MODE] + " 尚未在该视频上运行。" +
        '<div style="margin-top:8px"><button class="fx-btn is-primary fx-btn-sm" id="runbtn">' +
        '<svg class="fx-ico fx-ico-sm"><use href="#i-play"/></svg>立即推理</button></div>';
      mt.textContent = "";
      var btn = FX.$("runbtn");
      if (btn) btn.addEventListener("click", function () { runInfer(S.MODE); });
      if (FX.charts) FX.charts.renderProb();
      return;
    }
    if (r.error) {
      box.innerHTML = '<span style="color:var(--fx-fall)">推理失败：' + FX.esc(r.error) + "</span>";
      if (FX.charts) FX.charts.renderProb();
      return;
    }
    box.innerHTML = "窗口 " + r.win + " s / 步长 " + r.stride + " s · 窗口数 " + r.n_windows +
      " · 阈值 p≥" + r.thr + " · 姿态检出率 " + FX.pct(r.pose_rate, 0);
    mt.textContent = "单窗 " + r.ms_per_window + " ms · 特征 " + r.feature_dim + " 维 · 事件 " +
      (r.events || []).length + " 次";
    if (r.warn_pose) warn.innerHTML = '<div class="fx-alert is-warn" style="margin:10px 0 0">' +
      '<svg class="fx-ico fx-ico-sm"><use href="#i-alert"/></svg>' + FX.esc(r.warn_pose) + "</div>";
    else if (r.warn) warn.innerHTML = '<div class="fx-alert is-warn" style="margin:10px 0 0">' +
      '<svg class="fx-ico fx-ico-sm"><use href="#i-alert"/></svg>' + FX.esc(r.warn) + "</div>";
    if (FX.charts) FX.charts.renderProb();
  }

  function setMode(m) {
    S.MODE = m;
    FX.$$("#modesel button").forEach(function (b) { b.classList.toggle("on", b.dataset.mode === m); });
    FX.topModel(MODE_LABEL[m]);
    updateModePanel();
    renderVerdict();
    if (FX.charts) FX.charts.renderProb();
    if (elVideo) updateProbs(elVideo.currentTime || 0);
  }

  async function runInfer(m) {
    if (!S.data) return;
    try {
      FX.progress.show("提交推理…", 0.05, S.data.name + " · " + MODE_LABEL[m]);
      var j = await FX.post("api/infer", { name: S.data.name, model: m });
      S.activeJob = j.job;
      startPoll();
    } catch (e) {
      FX.progress.show("推理失败", 1, e.message);
      FX.toast("推理失败：" + e.message, "err");
      setTimeout(function () { FX.progress.hide(); }, 4500);
    }
  }

  /* ---------------------------------------------------------- 上传与队列 */
  async function upload(file) {
    if (!file) return;
    FX.progress.show("上传中…", 0, file.name);
    try {
      var r = await fetch("api/upload", {
        method: "POST",
        headers: { "X-Filename": encodeURIComponent(file.name) },
        body: file
      });
      var j = await r.json();
      if (!r.ok) throw new Error(j.error || ("HTTP " + r.status));
      S.activeJob = j.job;
      FX.progress.show("已上传，等待处理…", 0.02,
        FX.fmtSize(j.size) + " · 解码 " + j.seconds + " s · " + j.name);
      startPoll();
    } catch (e) {
      FX.progress.show("上传失败", 1, e.message);
      FX.toast(e.message, "err", "上传失败");
      setTimeout(function () { FX.progress.hide(); }, 5000);
    }
  }

  async function scan() {
    try {
      var j = await FX.post("api/scan", {});
      if (!j.queued) {
        FX.toast("videos 目录里没有待识别的视频", "info");
        return;
      }
      S.activeJob = j.job;
      startPoll();
      FX.progress.show("已加入队列", 0.02, j.queued + " 个视频：" + j.names.join("、"));
    } catch (e) {
      FX.toast("扫描失败：" + e.message, "err");
    }
  }

  function startPoll() {
    if (S.pollTimer) return;
    S.pollTimer = setInterval(poll, 900);
  }

  function stopPoll() {
    if (S.pollTimer) { clearInterval(S.pollTimer); S.pollTimer = null; }
  }

  async function poll() {
    if (!S.activeJob) { stopPoll(); return; }
    var j;
    try {
      j = await FX.api("api/job?id=" + encodeURIComponent(S.activeJob));
    } catch (e) {
      return;   // 服务重启时静默重试
    }
    showJobProgress(j);
    if (j.state === "queued") return;
    if (j.state === "running") return;
    if (j.state === "done") {
      var m = j.meta || {};
      FX.progress.show("识别完成", 1,
        (j.name || "") + " · 检出 " + (m.fall_count === undefined ? "?" : m.fall_count) +
        " 次跌倒 · " + (m.elapsed || "?") + " s");
      S.activeJob = null;
      stopPoll();
      await loadList(false);
      if (j.name) await select(j.name);
      setTimeout(function () { FX.progress.hide(); }, 2600);
      setTimeout(function () { hideJobProgress(); }, 3000);
      return;
    }
    if (j.state === "error") {
      FX.progress.show("处理失败", 1, j.error || "未知错误");
      S.activeJob = null;
      stopPoll();
      FX.toast(j.error || "处理失败", "err", j.name || "");
      setTimeout(function () { FX.progress.hide(); hideJobProgress(); }, 6000);
    }
  }

  function showJobProgress(j) {
    var p = FX.$("jobPanel");
    if (!p) return;
    p.classList.remove("fx-hidden");
    FX.$("jobStage").textContent = (j.name ? j.name + " · " : "") + (j.stage || j.state);
    FX.$("jobPct").textContent = Math.round((j.progress || 0) * 100) + "%";
    FX.$("jobBar").style.width = Math.round((j.progress || 0) * 100) + "%";
    FX.$("jobMsg").textContent = j.state === "queued"
      ? "排队中，等待前序任务完成"
      : (j.models && j.models.length ? "算法：" + j.models.join(" + ") : "算法：规则系统");
  }

  function hideJobProgress() {
    var p = FX.$("jobPanel");
    if (p) p.classList.add("fx-hidden");
  }

  /* ---------------------------------------------------------- 对顶部栏/总览的联动 */
  function homeStats() {
    var st = FX.$("kState");
    if (!st) return;
    st.textContent = S.activeJob ? "处理中" : (S.data ? "已加载" : "待机");
    st.style.color = S.activeJob ? "var(--fx-brand)" : (S.data ? "var(--fx-ok)" : "var(--fx-ink)");
    var model = FX.$("kModel");
    if (model) model.textContent = MODE_LABEL[S.MODE];
    var modelFoot = FX.$("kModelFoot");
    if (modelFoot) {
      modelFoot.textContent = S.MODE === "rule" ? "五级确定性判定 · 无可学习参数" : "五折集成 · 纯 CPU 前向";
    }
    // kEvents / kFps 是总览页的聚合口径（全部视频的事件总数、近期作业处理帧率），
    // 由 pages.loadOverview 负责；这里不再用当前视频的数值覆盖它们。
    var proc = FX.$("kProc");
    var r = S.MODE === "rule" ? null : dlOf(S.MODE);
    if (proc) proc.textContent = r && r.ms_per_window ? r.ms_per_window.toFixed(2) + " ms" : "—";
  }

  /* ---------------------------------------------------------- 初始化 */
  FX.detect = {
    init: function () {
      bindPlayers();

      var up = FX.$("upbtn"), file = FX.$("file"), lib = FX.$("libUpload"), scanBtn = FX.$("scanbtn");
      var openPicker = function () { if (file) file.click(); };
      if (up) up.addEventListener("click", openPicker);
      if (lib) lib.addEventListener("click", openPicker);
      if (file) file.addEventListener("change", function (e) {
        Array.prototype.slice.call(e.target.files || []).forEach(upload);
        e.target.value = "";
      });
      if (scanBtn) scanBtn.addEventListener("click", scan);

      FX.$$("#modesel button").forEach(function (b) {
        b.addEventListener("click", function () { setMode(b.dataset.mode); });
      });

      FX.bindDropzone(upload);
      loadList(true);
      loop();
    },

    refreshView: function () {
      if (FX.charts) FX.charts.renderAll();
      if (elVideo) updateProbs(elVideo.currentTime || 0);
    },

    setMode: setMode,
    select: select,
    loadList: loadList,
    homeStats: homeStats,
    upload: upload,
    scan: scan
  };
})(window);
