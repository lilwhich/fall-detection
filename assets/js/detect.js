/* ============================================================================
   detect.js · 视频检测工作台
   视频库 / 上传 / 扫描 / 删除 / 双画面同步 / 时间轴 / 事件日志 / 三模式切换
   全部对接现有接口：api/videos api/process api/infer api/job api/scan
   api/delete api/upload api/models
   ========================================================================== */
(function (global) {
  "use strict";

  var FX = global.FX, S = FX.state;

  // 动作分段配色分两套：SEG_COLOR 给右侧浅色状态卡的大字结论，
  // SEG_COLOR_DARK 给深色时间轴上的段块。同一语义、两种底色，不能混用。
  var SEG_COLOR = {
    "站立/行走": "var(--fx-ok)",
    "静止": "var(--fx-idle)",
    "倾斜": "var(--fx-warn)",
    "下坠": "var(--fx-suspect)",
    "倒地": "var(--fx-fall)"
  };
  var SEG_COLOR_DARK = {
    "站立/行走": "var(--fx-mon-ok)",
    "静止": "var(--fx-mon-idle)",
    "倾斜": "var(--fx-mon-warn)",
    "下坠": "var(--fx-mon-suspect)",
    "倒地": "var(--fx-mon-fall)"
  };
  var MODE_LABEL = { rule: "规则系统", mlp: "MLP", tcn: "TCN" };
  var CLASS_NAME = ["正常活动", "跌倒", "主动躺下"];
  var CLASS_COLOR = ["var(--fx-ok)", "var(--fx-fall)", "var(--fx-warn)"];
  var MIN_POSE_RATE = 0.65;
  var FUSION_REASON_ZH = {
    dl_confirmed: "双模型复核确认",
    dl_vetoed: "双模型复核否决",
    fallback_low_pose: "低姿态覆盖 · 规则兜底",
    fallback_no_dl: "无可用窗 · 规则兜底"
  };

  function fusionReasonText(code) {
    return FUSION_REASON_ZH[code] || "规则判定";
  }

  function videoPoseRate() {
    if (!S.data) return null;
    var dl = S.data.dl || {};
    var rates = [];
    ["mlp", "tcn"].forEach(function (k) {
      if (dl[k] && typeof dl[k].pose_rate === "number") rates.push(dl[k].pose_rate);
    });
    if (rates.length) return Math.min.apply(null, rates);
    var total = S.data.frames || S.frames.length || 0;
    if (S.data.meta && typeof S.data.meta.skel_frames === "number" && total > 0) {
      return S.data.meta.skel_frames / total;
    }
    return null;
  }

  function computeHybridSeries() {
    var empty = { points: [], source: "none", thr: 0.5, lowPose: false, poseRate: videoPoseRate() };
    if (!S.data) return empty;
    var hy = S.data.hybrid && !S.data.hybrid.error ? S.data.hybrid : null;
    var wMlp = hy && typeof hy.w_mlp === "number" ? hy.w_mlp : 0.6;
    var thr = hy && typeof hy.p_thr === "number" ? hy.p_thr : 0.5;
    var rate = videoPoseRate();
    var lowPose = (rate !== null && rate < MIN_POSE_RATE) ||
      !!(hy && (hy.events || []).some(function (e) { return e.fusion_reason === "fallback_low_pose"; }));

    var dl = S.data.dl || {};
    var m = dl.mlp && !dl.mlp.error && dl.mlp.probs && dl.mlp.times ? dl.mlp : null;
    var t = dl.tcn && !dl.tcn.error && dl.tcn.probs && dl.tcn.times ? dl.tcn : null;
    var pts = [], source = "none";

    if (m && t) {
      var mMap = {}, tMap = {};
      for (var i = 0; i < m.times.length; i++) mMap[Math.round(m.times[i] * 1000)] = m.probs[i][1];
      for (var j = 0; j < t.times.length; j++) tMap[Math.round(t.times[j] * 1000)] = t.probs[j][1];
      var keys = Object.keys(mMap).filter(function (k) { return Object.prototype.hasOwnProperty.call(tMap, k); })
        .map(Number).sort(function (a, b) { return a - b; });
      if (keys.length) {
        pts = keys.map(function (k) {
          return { t: k / 1000, p: wMlp * mMap[k] + (1 - wMlp) * tMap[k] };
        });
        source = "mlp+tcn";
      }
    }
    if (!pts.length && m) {
      pts = m.times.map(function (ts, idx) { return { t: ts, p: m.probs[idx][1] }; });
      source = "mlp";
    } else if (!pts.length && t) {
      pts = t.times.map(function (ts, idx) { return { t: ts, p: t.probs[idx][1] }; });
      source = "tcn";
    }
    return { points: pts, source: source, thr: thr, lowPose: lowPose, poseRate: rate };
  }

  function updateLowPoseBadge() {
    var el = FX.$("monLowPose");
    if (!el) return;
    if (!S.data) { el.hidden = true; return; }
    var hy = S.data.hybrid && !S.data.hybrid.error ? S.data.hybrid : null;
    var hasFallback = !!(hy && (hy.events || []).some(function (e) { return e.fusion_reason === "fallback_low_pose"; }));
    var rate = videoPoseRate();
    var show = hasFallback || (rate !== null && rate < MIN_POSE_RATE);
    if (!show) { el.hidden = true; return; }
    var pct = rate !== null ? Math.round(rate * 100) + "%" : "偏低";
    var txt = FX.$("monLowPoseText");
    if (txt) txt.textContent = "低姿态覆盖 " + pct + " · 已走规则兜底";
    el.title = "姿态检出率 " + pct + "（低于融合阈值 65%），深度学习窗口不可靠，当前已自动保留规则+能量判定";
    el.hidden = false;
  }

  function renderVerdictBand() {
    var band = FX.$("verdictBand");
    var icon = FX.$("vbIcon");
    var title = FX.$("vbTitle");
    var evBox = FX.$("vbEvents");
    var sup = FX.$("vbSupport");
    if (!band || !title || !evBox || !sup) return;
    updateLowPoseBadge();

    if (!S.data) {
      band.setAttribute("data-s", "idle");
      if (icon) icon.innerHTML = '<use href="#i-wave"/>';
      title.textContent = "融合判定：等待选择视频";
      evBox.innerHTML = "";
      sup.textContent = "规则 · MLP · TCN";
      return;
    }

    var allRule = S.data.events || [];
    var ruleConf = allRule.filter(function (e) { return e.gate !== "未参与"; }).length;
    var rulePend = allRule.length - ruleConf;
    var dm = dlOf("mlp"), dt = dlOf("tcn");
    var supParts = [
      "规则 " + ruleConf + " 次" + (rulePend > 0 ? "（+" + rulePend + " 形态未参与）" : ""),
      "MLP " + (dm && !dm.error && dm.n_windows ? (dm.events || []).length + " 次" : (dm && dm.error ? "失败" : "未推")),
      "TCN " + (dt && !dt.error && dt.n_windows ? (dt.events || []).length + " 次" : (dt && dt.error ? "失败" : "未推"))
    ];
    sup.textContent = "佐证：" + supParts.join(" · ");

    var hy = S.data.hybrid && !S.data.hybrid.error ? S.data.hybrid : null;
    if (!hy) {
      band.setAttribute("data-s", ruleConf > 0 ? "veto" : "idle");
      if (icon) icon.innerHTML = '<use href="#' + (ruleConf > 0 ? "i-alert" : "i-wave") + '"/>';
      title.textContent = "融合判定：尚未运行深度复核（规则 " + ruleConf + " 次）";
      evBox.innerHTML = "";
      return;
    }

    var kept = hy.events || [];
    var vetoed = hy.rejected || [];
    if (kept.length > 0) {
      band.setAttribute("data-s", "fall");
      if (icon) icon.innerHTML = '<use href="#i-alert"/>';
      title.textContent = "融合判定：检测到 " + kept.length + " 次跌倒";
      evBox.innerHTML = kept.map(function (e) {
        var rCode = e.fusion_reason || "";
        var isFb = rCode.indexOf("fallback_") === 0;
        var pTxt = typeof e.fusion_prob === "number" ? "p=" + e.fusion_prob.toFixed(3) + " · " : "";
        return '<button type="button" class="v3-vb-chip ' + (isFb ? "is-warn" : "is-fall") + '" data-seek="' + e.t + '" title="' +
          FX.esc("点击跳转 · " + (e.rule_route || e.route || "") + " 路 · " + fusionReasonText(rCode)) + '">' +
          e.t.toFixed(2) + "s · " + FX.esc(pTxt + fusionReasonText(rCode)) + "</button>";
      }).join("");
    } else if (vetoed.length > 0) {
      band.setAttribute("data-s", "veto");
      if (icon) icon.innerHTML = '<use href="#i-check"/>';
      title.textContent = "融合判定：无确认跌倒（复核否决 " + vetoed.length + " 次）";
      evBox.innerHTML = vetoed.map(function (e) {
        var pTxt = typeof e.fusion_prob === "number" ? "p=" + e.fusion_prob.toFixed(3) : "否决";
        return '<button type="button" class="v3-vb-chip is-warn" data-seek="' + e.t + '" title="' +
          FX.esc("点击查看被否决候选 · " + fusionReasonText(e.fusion_reason)) + '">' +
          e.t.toFixed(2) + "s · " + FX.esc(pTxt) + " · 已否决</button>";
      }).join("");
    } else {
      band.setAttribute("data-s", "ok");
      if (icon) icon.innerHTML = '<use href="#i-check"/>';
      title.textContent = "融合判定：未检出跌倒";
      evBox.innerHTML = rulePend > 0
        ? '<span class="fx-hint">已忽略 ' + rulePend + " 条未参与门控的形态段</span>"
        : "";
    }

    FX.$$("#vbEvents [data-seek]").forEach(function (btn) {
      btn.addEventListener("click", function () { seek(parseFloat(btn.dataset.seek) + 0.12); });
    });
  }

  var elVideo = null, elFeature = null;

  /* ---------------------------------------------------------- 模型可用性 */
  // /api/models 的 state ∈ ok / missing / incompatible / error。
  // 不可用时按钮必须显式禁用并给出原因，不能让用户点了才发现没权重。
  function modelState(m) {
    if (m === "rule") return { ok: true, reason: "", label: "确定性判定" };
    var i = (S.modelStat || {})[m];
    if (!i) return { ok: null, reason: "尚未查询到模型状态", label: "" };
    return {
      ok: !!i.available,
      reason: i.reason || "",
      label: i.weights_set_label || "",
      state: i.state
    };
  }

  /* ---------------------------------------------------------- 三引擎快览行（只读现有状态） */
  function renderEngineQuick() {
    var box = FX.$("engineQuick");
    if (!box) return;
    var items = ["rule", "mlp", "tcn"].map(function (m) {
      var ms = modelState(m);
      var label = m === "rule" ? "规则" : m.toUpperCase();
      var val = "—", cls = "v3-eng-pill" + (S.MODE === m ? " on" : "");
      if (ms.ok === false) {
        val = "缺权重";
        cls += " is-missing";
      } else if (!S.data) {
        val = "—";
      } else if (m === "rule") {
        var rc = S.data.fall_count || 0;
        val = rc + " 次";
        cls += rc > 0 ? " is-hit" : " is-ok";
      } else {
        var d = dlOf(m);
        if (!d) {
          val = "未推";
        } else if (d.error) {
          val = "失败";
          cls += " is-missing";
        } else if (!d.n_windows) {
          val = "过短";
        } else {
          var dc = (d.events || []).length;
          val = dc + " 次";
          cls += dc > 0 ? " is-hit" : " is-ok";
        }
      }
      return '<button type="button" class="' + cls + '" data-qmode="' + m + '" title="' +
        FX.esc(label + "：" + val + (ms.ok === false ? "（" + ms.reason + "）" : "（点击切换）")) + '">' +
        "<span>" + label + "</span><b>" + FX.esc(val) + "</b></button>";
    });
    if (S.data && S.data.hybrid && !S.data.hybrid.error) {
      var hy = S.data.hybrid;
      var hc = hy.fall_count || 0;
      var hCls = "v3-eng-pill" + (hc > 0 ? " is-hit" : " is-ok");
      var hTip = "两阶段融合结论（规则候选 " + (hy.n_candidates || 0) + " → 确认 " + hc + "，DL 否决 " +
        ((hy.rejected || []).length) + "）";
      var hTag = hc > 0 && (hy.events || []).some(function (e) { return e.fusion_reason === "fallback_no_dl"; })
        ? "（含兜底）" : "";
      items.push('<span class="' + hCls + '" title="' + FX.esc(hTip + hTag) + '"><span>融合</span><b>' +
        hc + " 次</b></span>");
    }
    box.innerHTML = items.join("");
    FX.$$("#engineQuick [data-qmode]").forEach(function (b) {
      b.addEventListener("click", function () {
        var m = b.dataset.qmode;
        var ms = modelState(m);
        if (ms.ok === false) {
          FX.toast(MODE_LABEL[m] + " 权重不可用", "err", ms.reason);
          return;
        }
        setMode(m);
      });
    });
  }

  function applyModelAvailability() {
    FX.$$("#modesel button").forEach(function (b) {
      var m = b.dataset.mode, s = modelState(m), miss = s.ok === false;
      b.classList.toggle("is-missing", miss);
      b.setAttribute("aria-disabled", miss ? "true" : "false");
      b.title = miss ? ("不可用 · " + s.reason)
        : (m === "rule" ? "确定性判定，免训练" : (s.label || "五折集成 · CPU 前向"));
    });
    if (S.MODE !== "rule" && modelState(S.MODE).ok === false) {
      var lost = MODE_LABEL[S.MODE], why = modelState(S.MODE).reason;
      setMode("rule");
      FX.toast(lost + " 权重不可用，已切回规则系统", "err", why);
    }
    updateModePanel();
    renderEngineQuick();
  }

  async function loadModelStat() {
    try {
      var d = await FX.getModels();
      S.modelStat = d.models || {};
      applyModelAvailability();
    } catch (e) {
      FX.toast("模型状态查询失败：" + e.message, "err");
    }
  }

  /* ---------------------------------------------------------- 视频库 */
  function renderLib() {
    var box = FX.$("tabs");
    if (!box) return;
    var count = FX.$("navVideoCount");
    if (count) count.textContent = String(S.LIST.length);

    if (!S.LIST.length) {
      box.innerHTML = '<div class="fx-empty">视频库为空<br><span style="font-size:11.5px">点「添加视频」上传，或把文件拖进窗口</span></div>';
      renderPick();
      return;
    }
    box.innerHTML = "";
    S.LIST.forEach(function (f) {
      var b = document.createElement("button");
      b.className = "fx-videoitem" + (f.id === S.cur ? " on" : "");
      b.dataset.id = f.id;
      b.dataset.video = f.id;
      // 检出次数分两档：过门控的「确认」与仅形态段推断的「待核」。
      // 二者都算进 fall_count，但含义不同，混在一起看会被误读成误报数。
      var total = f.fall_count || 0;
      var conf = (f.confirmed_count === undefined ? total : f.confirmed_count) || 0;
      var badge;
      if (total <= 0) {
        // 真值是跌倒却没报事件 = 漏检，不能写成「无事件」当阴性结果
        badge = f.truth === "fall"
          ? '<span class="fx-badge is-warn">未检出</span>'
          : '<span class="fx-badge is-ok">无事件</span>';
      } else if (conf >= total) {
        badge = '<span class="fx-badge is-fall"><i class="fx-dot"></i>' + total + " 次</span>";
      } else if (conf <= 0) {
        badge = '<span class="fx-badge is-suspect">' + total + " 次未确认</span>";
      } else {
        badge = '<span class="fx-badge is-fall"><i class="fx-dot"></i>' + conf + " 次</span>" +
          '<span class="fx-badge is-line">+' + (total - conf) + " 待核</span>";
      }
      var truth = f.truth
        ? '<span class="fx-vi-truth' + (f.truth === "fall" ? " is-fall" : "") + '">' +
          FX.esc(f.truth_label || f.truth) + "</span>"
        : "";
      var subsetTag = f.in_acceptance_subset
        ? '<span class="fx-badge is-line" title="素材">素材</span>'
        : "";
      var tip = [];
      if (f.in_acceptance_subset) tip.push("素材");
      if (f.truth) tip.push("真实标签：" + (f.truth_label || f.truth) + (f.source ? " · " + f.source : ""));
      if (f.note) tip.push(f.note);
      if (total > 0) {
        tip.push("检出 " + total + " 次：门控确认 " + conf + " 次，形态段推断 " + (total - conf) + " 次");
      }
      if (tip.length) b.title = tip.join("\n");
      var thumb = f.poster
        ? '<img class="fx-vi-thumb" src="' + FX.esc(f.poster) + '" alt="">'
        : '<span class="fx-vi-thumb">无图</span>';
      b.innerHTML =
        thumb +
        '<span class="fx-vi-name">' + FX.esc(f.id) + "</span>" + truth +
        '<span class="fx-vi-meta">' + badge + subsetTag +
        '<span class="fx-vi-del" role="button" title="移除该视频及其生成文件" data-del="' + FX.esc(f.id) + '">' +
        '<svg class="fx-ico fx-ico-sm"><use href="#i-x"/></svg></span></span>';
      b.addEventListener("click", function (e) {
        var del = e.target.closest("[data-del]");
        if (del) { e.stopPropagation(); removeVideo(del.dataset.del); return; }
        closeLib();
        select(f.id);
      });
      box.appendChild(b);
    });
    renderPick();
  }

  /* 下拉触发器的当前项摘要：缩略图 + 名称 + 真值/时长 */
  function renderPick() {
    var thumb = FX.$("libCurThumb");
    if (!thumb) return;
    var cnt = FX.$("libCount");
    if (cnt) cnt.textContent = String(S.LIST.length);
    var note = FX.$("libNote");
    var cur = null;
    S.LIST.forEach(function (f) { if (f.id === S.cur) cur = f; });
    if (cur) {
      thumb.style.backgroundImage = cur.poster ? 'url("' + cur.poster + '")' : "";
      FX.$("libCurName").textContent = cur.id;
      var bits = [];
      if (cur.truth_label) bits.push(cur.truth_label);
      if (cur.duration) bits.push(cur.duration.toFixed(2) + " s");
      if (cur.fps) bits.push(cur.fps + "fps");
      FX.$("libCurMeta").textContent = bits.join(" · ");
      // 选择条右侧：真实标签 + 来源 + 实测说明（面试讲解时可直接照着念）
      if (note) {
        var seg = [];
        if (cur.in_acceptance_subset) seg.push("素材");
        if (cur.truth) seg.push("真实标签：" + (cur.truth_label || cur.truth));
        if (cur.source) seg.push(cur.source);
        if (cur.note) seg.push(cur.note);
        note.textContent = seg.join("　·　");
        note.title = seg.join("\n");
      }

      function tipText() {
        var t = [];
        if (cur.truth) t.push("真实标签：" + (cur.truth_label || cur.truth) + (cur.source ? " · " + cur.source : ""));
        if (cur.note) t.push(cur.note);
        return t.join("\n");
      }
      var btn = FX.$("libTrigger");
      if (btn) btn.title = tipText();
    } else {
      thumb.style.backgroundImage = "";
      FX.$("libCurName").textContent = S.LIST.length ? "选择视频" : "视频库为空";
      FX.$("libCurMeta").textContent = S.LIST.length
        ? "共 " + S.LIST.length + " 段，点击展开" : "点「上传」或把文件拖进窗口";
      if (note) { note.textContent = ""; note.title = ""; }
    }
  }

  function closeLib() {
    var pick = FX.$("libPick");
    if (pick) pick.classList.remove("open");
    var btn = FX.$("libTrigger");
    if (btn) btn.setAttribute("aria-expanded", "false");
  }

  function toggleLib() {
    var pick = FX.$("libPick");
    if (!pick) return;
    var on = !pick.classList.contains("open");
    if (on) {
      // 下方空间不足时向上翻（视频库在页面下部，向下展开会被视口截断）
      var r = pick.getBoundingClientRect();
      var below = window.innerHeight - r.bottom;
      pick.classList.toggle("is-up", below < 380 && r.top > below);
    }
    pick.classList.toggle("open", on);
    FX.$("libTrigger").setAttribute("aria-expanded", on ? "true" : "false");
    if (on) {
      var onItem = FX.$("tabs").querySelector(".fx-videoitem.on");
      if (onItem && onItem.scrollIntoView) onItem.scrollIntoView({ block: "nearest" });
    }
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
    var tpSvg = FX.$("tlProbSvg");
    if (tpSvg) tpSvg.innerHTML = "";
    var tpCur = FX.$("tlProbCursor");
    if (tpCur) tpCur.style.left = "0%";
    var tpLbl = FX.$("tlProbLabel");
    if (tpLbl) tpLbl.textContent = "融合 p(fall)";
    hideTlTip();
    FX.$("dur").textContent = "—";
    FX.$("st").textContent = "暂无视频";
    FX.$("st").style.color = "var(--fx-idle)";
    FX.$("cnt").textContent = "0";
    FX.$("monName").textContent = "未选择";
    FX.$("monSpec").textContent = "—";
    FX.$("meta").textContent = "";
    FX.$("tlHint").textContent = "—";
    FX.$("monT").textContent = "0.00";
    // 状态条 / 报警叠层 / 加载态要一起复位，否则切走视频后会残留上一条的报警
    setMonState("idle", "未选择视频");
    setMonAlert("");
    setMonLoading(false);
    FX.$("evlist").innerHTML = "";
    FX.$("badge").innerHTML = "";
    FX.$("log").innerHTML = '<tr><td colspan="4" class="fx-empty">选择视频后显示逐帧动作分段与跌倒事件</td></tr>';
    renderVerdictBand();
    renderEngineQuick();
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
    renderVerdictBand();
    updateModePanel();
    renderEngineQuick();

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
    var ok = await FX.confirm({
      title: "移除视频",
      message: "移除「" + id + "」？",
      detail: "会同时删除该视频与其生成的特征视频、数据文件。",
      okText: "移除",
      danger: true
    });
    if (!ok) return;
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

    // 把视频真实宽高比写给所在舞台，CSS 据此让元素框贴合画面（object-fit:contain
    // 保证画面完整、不裁切人体），画面以外区域由机身色填充。
    // 主画面与特征视图各有一个舞台，靠 closest 就近取，不会串。
    function applyAspect(v) {
      if (!v || !v.videoWidth || !v.videoHeight) return;
      var stage = v.closest(".fx-mon-stage");
      if (stage) stage.style.setProperty("--fx-ar", (v.videoWidth / v.videoHeight).toFixed(4));
    }

    elVideo.addEventListener("play", function () { if (elFeature && elFeature.src) elFeature.play().catch(function () {}); });
    elVideo.addEventListener("pause", function () { if (elFeature && elFeature.src) elFeature.pause(); });
    elVideo.addEventListener("seeking", syncFeature);
    elVideo.addEventListener("timeupdate", syncFeature);
    elVideo.addEventListener("ratechange", function () {
      if (elFeature && elFeature.src) elFeature.playbackRate = elVideo.playbackRate;
    });
    elVideo.addEventListener("loadedmetadata", function () {
      if (elVideo.currentTime < 0.02) { try { elVideo.currentTime = 0.04; } catch (e) {} }
      applyAspect(elVideo);
      updatePlayBtn();
    });
    elVideo.addEventListener("play", updatePlayBtn);
    elVideo.addEventListener("pause", updatePlayBtn);
    // 加载态只在「确实有 src」时出现：清空视频时 removeAttribute + load 也会触发
    // loadstart，不加这道判断会把空态盖成一直转圈。loadeddata / error 都要收，
    // 否则视频加载失败时遮罩会永远留着。
    elVideo.addEventListener("loadstart", function () {
      if (elVideo.getAttribute("src")) setMonLoading(true);
    });
    elVideo.addEventListener("loadeddata", function () { setMonLoading(false); });
    elVideo.addEventListener("error", function () { setMonLoading(false); });
    elFeature.addEventListener("loadedmetadata", function () {
      applyAspect(elFeature);
      syncFeature();
      if (elVideo && !elVideo.paused) elFeature.play().catch(function () {});
    });

    var btn = FX.$("playPause");
    if (btn) btn.addEventListener("click", function () {
      if (!elVideo || !elVideo.src) return;
      if (elVideo.paused) elVideo.play().catch(function () {}); else elVideo.pause();
    });
    var vfBtn = FX.$("vfToggle");
    if (vfBtn) vfBtn.addEventListener("click", function () {
      var wrap = FX.$("canvases");
      if (!wrap) return;
      var hide = wrap.classList.toggle("is-vf-hidden");
      vfBtn.setAttribute("aria-pressed", hide ? "false" : "true");
      var txt = FX.$("vfToggleText");
      if (txt) txt.textContent = hide ? "显示骨架" : "隐藏骨架";
      if (FX.motion) FX.motion.stateSwitch(wrap);
      if (FX.charts) setTimeout(function () { FX.charts.renderAll(); }, 120);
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

  /* ---------------------------------------------------------- 监控工作站状态条 */
  // 状态条与报警叠层每帧都会被 tickOnce 刷新，用这两个 key 缓存上一次写入的值，
  // 值没变就不碰 DOM——否则每帧 setAttribute + textContent 会白白触发样式重算。
  var monKey = "", monAlertKey = "";

  // s 对应 CSS 里的 [data-s]：idle 未选择 / ready 已暂停 / run 分析中 / fall 检测到跌倒
  function setMonState(s, text) {
    var key = s + "|" + text;
    if (key === monKey) return;
    monKey = key;
    var el = FX.$("monState");
    if (!el) return;
    el.setAttribute("data-s", s);
    var b = el.querySelector("b");
    if (b) b.textContent = text;
  }

    // 空串表示收起叠层；叠层只在真的处于报警区间时出现，不做常驻提示
  function setMonAlert(text) {
    if (text === monAlertKey) return;
    monAlertKey = text;
    var el = FX.$("monAlert");
    if (!el) return;
    if (!text) { el.hidden = true; return; }
    var t = FX.$("monAlertText");
    if (t) t.textContent = text;
    el.hidden = false;
    if (FX.motion) FX.motion.alertIn(el);
  }

  function setMonLoading(on) {
    var el = FX.$("monLoad");
    if (el) el.hidden = !on;
  }

  // 状态条的唯一入口：报警优先于播放状态，没视频时一律回落到「未选择视频」。
  // 规则模式由 tickOnce 调用，模型模式由 updateProbs 调用，两条路径互不覆盖。
  function setMonVerdict(fall) {
    if (!S.data) { setMonState("idle", "未选择视频"); setMonAlert(""); return; }
    if (fall) { setMonState("fall", "检测到跌倒"); setMonAlert("跌倒事件"); return; }
    setMonAlert("");
    var paused = !!elVideo && elVideo.paused;
    setMonState(paused ? "ready" : "run", paused ? "已暂停" : "分析中");
  }

  /* ---------------------------------------------------------- 时间轴悬停与融合曲线 */
  function hideTlTip() {
    var tip = FX.$("tlTip");
    if (tip) tip.hidden = true;
  }

  function showTlTip(pct, html) {
    var tip = FX.$("tlTip");
    if (!tip) return;
    var p = Math.max(0, Math.min(100, pct));
    tip.style.left = p + "%";
    tip.classList.toggle("is-left", p < 16);
    tip.classList.toggle("is-right", p > 84);
    tip.innerHTML = html;
    tip.hidden = false;
  }

  var _tlProbSeries = null;

  function renderTimelineProb() {
    var box = FX.$("tlProb");
    var svg = FX.$("tlProbSvg");
    var lbl = FX.$("tlProbLabel");
    if (!box || !svg) return;
    var s = computeHybridSeries();
    _tlProbSeries = s;
    box.classList.toggle("is-lowpose", !!s.lowPose);
    if (!S.data || !s.points.length) {
      svg.innerHTML = "";
      if (lbl) lbl.textContent = S.data ? "未运行深度模型，无融合概率曲线" : "融合 p(fall)";
      return;
    }
    var thrY = ((1 - s.thr) * 100).toFixed(1);
    var coords = s.points.map(function (pt) {
      var x = Math.max(0, Math.min(1000, pt.t / S.dur * 1000));
      var y = Math.max(3, Math.min(97, (1 - pt.p) * 100));
      return [x, y];
    });
    var lineD = coords.map(function (c, i) {
      return (i === 0 ? "M" : "L") + c[0].toFixed(1) + "," + c[1].toFixed(1);
    }).join(" ");
    var firstX = coords[0][0].toFixed(1);
    var lastX = coords[coords.length - 1][0].toFixed(1);
    var areaD = lineD + " L" + lastX + ",100 L" + firstX + ",100 Z";
    svg.setAttribute("viewBox", "0 0 1000 100");
    svg.innerHTML =
      '<line class="v3-tl-prob-thr" x1="0" y1="' + thrY + '" x2="1000" y2="' + thrY + '" vector-effect="non-scaling-stroke"></line>' +
      '<path class="v3-tl-prob-area" d="' + areaD + '"></path>' +
      '<path class="v3-tl-prob-line" d="' + lineD + '" vector-effect="non-scaling-stroke"></path>';
    if (lbl) {
      lbl.textContent = s.lowPose
        ? "低姿态不可信 · " + (s.poseRate !== null ? Math.round(s.poseRate * 100) + "%" : "<65%") + "（虚线仅供参考）"
        : "融合 p(fall) · " + s.source + " · 阈值 " + s.thr.toFixed(2);
    }
  }

  function findHybridEntry(list, t) {
    for (var i = 0; i < (list || []).length; i++) {
      if (Math.abs((list[i].t || 0) - t) < 0.05) return list[i];
    }
    return null;
  }

  function renderTimeline() {
    var tl = FX.$("tl");
    if (!tl || !S.data) return;
    tl.querySelectorAll(".fx-seg,.fx-evmark").forEach(function (e) { e.remove(); });
    hideTlTip();
    (S.data.segments || []).forEach(function (s) {
      var d = document.createElement("div");
      d.className = "fx-seg";
      d.style.left = (s.start / S.dur * 100) + "%";
      d.style.width = Math.max(0.6, (s.end - s.start) / S.dur * 100) + "%";
      // 段块落在深色画布上，用暗底语义色；未知标签退到 idle 而不是写死灰
      d.style.background = SEG_COLOR_DARK[s.label] || "var(--fx-mon-idle)";
      if ((s.end - s.start) > 0.42) d.textContent = s.label;
      d.title = s.label + " " + s.start.toFixed(2) + "–" + s.end.toFixed(2) + " s";
      d.addEventListener("click", function (e) {
        e.stopPropagation();
        seek((s.start + s.end) / 2);
      });
      tl.appendChild(d);
    });

    var hy = S.data.hybrid && !S.data.hybrid.error ? S.data.hybrid : null;
    var hyKept = hy ? (hy.events || []) : [];
    var hyRej = hy ? (hy.rejected || []) : [];
    var seenRej = {};

    function addMark(ev, kind, hyItem) {
      var pct = Math.max(0, Math.min(100, ev.t / S.dur * 100));
      var m = document.createElement("div");
      m.className = "fx-evmark" + (kind === "veto" ? " is-veto" : (kind === "pending" ? " is-pending" : ""));
      m.style.left = pct + "%";
      m.setAttribute("tabindex", "0");
      var routeTxt = (hyItem && hyItem.rule_route) || ev.route || "—";
      var reasonCode = hyItem ? hyItem.fusion_reason : "";
      var reasonTxt = kind === "pending"
        ? "形态推断未参与门控"
        : (reasonCode ? fusionReasonText(reasonCode) : "规则事件（待深度复核）");
      var probTxt = hyItem && typeof hyItem.fusion_prob === "number"
        ? "p=" + hyItem.fusion_prob.toFixed(3) + "（" + (hyItem.fusion_source || "dl") + "）"
        : (reasonCode === "fallback_low_pose" ? "无 DL 复核 · 低姿态兜底" : "无 DL 概率");
      var tipHtml =
        '<div class="fx-tl-tip-head"><b>' + ev.t.toFixed(2) + " s</b>" +
        '<span class="fx-badge ' + (kind === "veto" ? "is-warn" : (kind === "pending" ? "is-line" : "is-fall")) + '">' +
        FX.esc(reasonTxt) + "</span></div>" +
        '<div class="fx-tl-tip-meta">路线：' + FX.esc(routeTxt) + " · " +
        '<span class="fx-tl-tip-prob' + (kind === "veto" ? " is-warn" : "") + '">' + FX.esc(probTxt) + "</span></div>" +
        (ev.detail ? '<div class="fx-tl-tip-meta">' + FX.esc(ev.detail) + "</div>" : "");
      m.setAttribute("aria-label", ev.t.toFixed(2) + " 秒 " + reasonTxt);
      m.addEventListener("mouseenter", function () { showTlTip(pct, tipHtml); });
      m.addEventListener("focus", function () { showTlTip(pct, tipHtml); });
      m.addEventListener("mouseleave", hideTlTip);
      m.addEventListener("blur", hideTlTip);
      m.addEventListener("click", function (e) {
        e.stopPropagation();
        seek(ev.t + 0.12);
      });
      tl.appendChild(m);
    }

    (S.data.events || []).forEach(function (e) {
      if (e.gate === "未参与") {
        addMark(e, "pending", null);
        return;
      }
      var k = findHybridEntry(hyKept, e.t);
      var r = findHybridEntry(hyRej, e.t);
      if (r) {
        seenRej[Math.round(r.t * 100)] = true;
        addMark(e, "veto", r);
      } else {
        addMark(e, "fall", k);
      }
    });
    hyRej.forEach(function (r) {
      if (!seenRej[Math.round((r.t || 0) * 100)]) addMark(r, "veto", r);
    });

    tl.onclick = function (e) {
      var r = tl.getBoundingClientRect();
      seek((e.clientX - r.left) / r.width * S.dur);
    };
    renderTimelineProb();
  }

  function seek(t) {
    if (!elVideo || !elVideo.src) return;
    var tt = Math.max(0, Math.min(S.dur - 0.02, t));
    try {
      elVideo.currentTime = tt;
      if (elFeature && elFeature.src) elFeature.currentTime = tt;
    } catch (e) {}
    tickOnce();
    if (FX.motion) {
      var ph = FX.$("ph");
      if (ph) FX.motion.timelineSeek(ph);
      var tl = FX.$("tl");
      if (tl) {
        var marks = tl.querySelectorAll(".fx-evmark");
        if (marks.length) {
          var best = null, bd = Infinity;
          marks.forEach(function (mk) {
            var pct = parseFloat(mk.style.left) || 0;
            var d = Math.abs(pct / 100 * S.dur - tt);
            if (d < bd) { bd = d; best = mk; }
          });
          if (best && bd < 0.7) FX.motion.pulseMarker(best);
        }
      }
    }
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
        detail: FX.esc(s.label) + " 段 " + s.start.toFixed(2) + "–" + s.end.toFixed(2) + " s",
        route: "—"
      });
    });
    (S.data.events || []).forEach(function (e) {
      rows.push({
        t: e.t, kind: "fall", label: "跌倒",
        detail: FX.esc(e.detail || "") + "；" + FX.esc(e.evidence || "") +
          (e.gate_note ? '；<span style="color:var(--fx-ok)">' + FX.esc(e.gate_note) + "</span>" : ""),
        route: e.route
      });
    });
    (S.data.rejected || []).forEach(function (e) {
      rows.push({
        t: e.t, kind: "reject", label: "疑似倒地",
        detail: FX.esc(e.detail || "") + "；" + FX.esc(e.evidence || "") +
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
    var fallNow = false;
    if (f) {
      FX.$("tnow").textContent = t.toFixed(2);
      // 控制栏的播放位置读数：与右侧状态卡的「当前时刻」同值，两处各司其职
      var mt = FX.$("monT");
      if (mt) mt.textContent = t.toFixed(2);
      var pctLeft = Math.min(100, t / S.dur * 100) + "%";
      var ph = FX.$("ph");
      if (ph) ph.style.left = pctLeft;
      var tpCur = FX.$("tlProbCursor");
      if (tpCur) tpCur.style.left = pctLeft;
      if (S.MODE === "rule") {
        FX.$("st").textContent = f.state;
        FX.$("st").style.color = SEG_COLOR[f.state] || "var(--fx-idle)";
        fallNow = f.state === "倒地" && (S.data.events || []).some(function (e) {
          return Math.abs(e.t - f.t) < 0.6;
        });
        FX.$("badge").innerHTML = fallNow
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
    // 规则模式由这里收口写状态条；模型模式的 setMonVerdict 已经在 updateProbs 里
    // 按报警区间调过，再调一次会用规则模式的 fallNow 覆盖掉，所以必须加模式判断。
    if (S.MODE === "rule") setMonVerdict(fallNow);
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
      // 规则系统是确定性判定，tickOnce 已经写好大字状态与报警徽标，这里绝不能覆盖
      // （此前无条件清掉，导致规则系统的判定与跌倒报警永远显示不出来）。
      // 只有切到模型（MLP / TCN）且尚未推理时，才需要把残留的规则系统结论清掉，
      // 否则会看起来像模型给了结论。
      if (S.MODE !== "rule") {
        var stEl = FX.$("st");
        if (stEl) {
          stEl.textContent = "未运行";
          stEl.style.color = "var(--fx-ink-3)";
        }
        if (FX.$("badge")) FX.$("badge").innerHTML = "";
        // 模型没跑过就没有报警可谈，状态条回落到播放状态
        setMonVerdict(false);
      }
      if (FX.$("stSource")) FX.$("stSource").textContent = S.MODE === "rule" ? "规则系统" : MODE_LABEL[S.MODE] + "（未运行）";
      return;
    }
    if (r.trusted === false) {
      // 低姿态覆盖率：模型照样会吐一个 softmax 分布，但那是无意义的。
      // 这里把概率与大字结论一并撤掉，只留「输入不可信」，避免被当成本模型的判断。
      ids.forEach(function (p) {
        var b = FX.$(p[0]), v = FX.$(p[1]);
        if (b) b.style.width = "0%";
        if (v) v.textContent = "—";
      });
      if (box) { box.classList.add("is-off"); box.style.opacity = ".38"; }
      if (FX.$("st")) {
        FX.$("st").textContent = "输入不可信";
        FX.$("st").style.color = "var(--fx-fall)";
      }
      if (FX.$("badge")) FX.$("badge").innerHTML = "";
      // 输入不可信时不报警：概率分布已撤掉，叠层留着一会儿就自相矛盾
      setMonVerdict(false);
      if (FX.$("stSource")) {
        FX.$("stSource").textContent = MODE_LABEL[S.MODE] + " · 姿态输入不足";
      }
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
    var thr = (typeof r.thr === "number") ? r.thr : 0.5;
    // 大字状态与报警徽标同口径：仅当 argmax==跌倒 且 p_fall >= thr 才显示「跌倒」；
    // argmax 为跌倒但未达报警阈值时明确标注未达阈值，避免与无报警徽标自相矛盾。
    if (cls === 1 && p[1] < thr) {
      FX.$("st").textContent = CLASS_NAME[1] + "（未达报警阈值）";
      FX.$("st").style.color = "var(--fx-warn)";
    } else {
      FX.$("st").textContent = CLASS_NAME[cls];
      FX.$("st").style.color = CLASS_COLOR[cls];
    }

    // 模型的报警按「报警区间」判定（起止时间），规则系统按「事件点 ± 0.6s」判定，
    // 两套口径不同，但都只把「此刻确实在报警」传给状态条
    var inEv = (r.events || []).some(function (e) { return t >= e.t_start - 0.01 && t <= e.t_end + 0.01; });
    setMonVerdict(inEv);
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
    var ms = modelState(S.MODE);
    if (ms.ok === false) {
      box.innerHTML = '<span style="color:var(--fx-fall)">' + FX.esc(MODE_LABEL[S.MODE]) +
        " 权重不可用</span><div class=\"fx-hint\" style=\"margin-top:6px\">" + FX.esc(ms.reason) +
        "</div><div class=\"fx-hint\" style=\"margin-top:6px\">" +
        "从 Release 下载 models-v1 的 nested 权重解压到 acceptance/models_nested/ 后刷新页面</div>";
      mt.textContent = "";
      updateProbs(elVideo ? elVideo.currentTime || 0 : 0);
      if (FX.charts) FX.charts.renderProb();
      return;
    }
    var r = dlOf(S.MODE);
    if (!r) {
      box.innerHTML = MODE_LABEL[S.MODE] + " 尚未在该视频上运行。" +
        '<div style="margin-top:8px"><button class="fx-btn is-primary fx-btn-sm" id="runbtn">' +
        '<svg class="fx-ico fx-ico-sm"><use href="#i-play"/></svg>立即推理</button></div>';
      mt.textContent = "";
      mt.removeAttribute("data-event-count");
      var btn = FX.$("runbtn");
      if (btn) btn.addEventListener("click", function () { runInfer(S.MODE); });
      updateProbs(elVideo ? elVideo.currentTime || 0 : 0);
      if (FX.charts) FX.charts.renderProb();
      return;
    }
    if (r.error) {
      box.innerHTML = '<span style="color:var(--fx-fall)">推理失败：' + FX.esc(r.error) +
        "</span><div style=\"margin-top:8px\"><button class=\"fx-btn fx-btn-sm\" id=\"runbtn\">" +
        '<svg class="fx-ico fx-ico-sm"><use href="#i-refresh"/></svg>重试</button></div>';
      mt.textContent = "";
      mt.removeAttribute("data-event-count");
      var rb = FX.$("runbtn");
      if (rb) rb.addEventListener("click", function () { runInfer(S.MODE); });
      updateProbs(elVideo ? elVideo.currentTime || 0 : 0);
      if (FX.charts) FX.charts.renderProb();
      return;
    }
    if (!r.n_windows) {
      box.innerHTML = '<span style="color:var(--fx-warn)">' +
        FX.esc(r.note || "视频短于一个推理窗口，无法推理") + "</span>" +
        '<div class="fx-hint" style="margin-top:6px">至少需要 ' + (r.win || 1.0) +
        " s 连续画面（当前片段不足）</div>";
      mt.textContent = "0 个窗口 · 特征 " + r.feature_dim + " 维";
      if (FX.charts) FX.charts.renderProb();
      return;
    }
    box.innerHTML = "窗口 " + r.win + " s / 步长 " + r.stride + " s · 窗口数 " + r.n_windows +
      " · 阈值 p≥" + r.thr + " · 姿态检出率 " + FX.pct(r.pose_rate, 0) +
      '<div style="margin-top:8px"><button class="fx-btn fx-btn-sm" id="runbtn2">' +
      '<svg class="fx-ico fx-ico-sm"><use href="#i-refresh"/></svg>重新推理</button></div>';
    var rb2 = FX.$("runbtn2");
    if (rb2) rb2.addEventListener("click", function () { runInfer(S.MODE); });
    var evCnt = (r.events || []).length;
    mt.textContent = "单窗 " + r.ms_per_window + " ms · 特征 " + r.feature_dim + " 维 · 事件 " +
      evCnt + " 次";
    mt.setAttribute("data-event-count", String(evCnt));
    if (r.warn_pose) warn.innerHTML = '<div class="fx-alert is-warn" style="margin:10px 0 0">' +
      '<svg class="fx-ico fx-ico-sm"><use href="#i-alert"/></svg>' + FX.esc(r.warn_pose) + "</div>";
    else if (r.warn) warn.innerHTML = '<div class="fx-alert is-warn" style="margin:10px 0 0">' +
      '<svg class="fx-ico fx-ico-sm"><use href="#i-alert"/></svg>' + FX.esc(r.warn) + "</div>";
    if (FX.charts) FX.charts.renderProb();
    renderEngineQuick();
  }

  function setMode(m) {
    var ms = modelState(m);
    if (ms.ok === false) {
      // 深链接（#detect,mlp,2）或脚本调用也可能指向缺失模型，这里统一拦下
      FX.toast(MODE_LABEL[m] + " 权重不可用，保持规则系统", "err", ms.reason);
      m = "rule";
    }
    S.MODE = m;
    FX.$$("#modesel button").forEach(function (b) {
      var on = b.dataset.mode === m;
      b.classList.toggle("on", on);
      b.setAttribute("aria-pressed", on ? "true" : "false");
    });
    FX.topModel(MODE_LABEL[m]);
    updateModePanel();
    renderVerdict();
    renderEngineQuick();
    if (FX.motion) FX.motion.stateSwitch(FX.$("st"));
    if (FX.charts) FX.charts.renderProb();
    if (elVideo) updateProbs(elVideo.currentTime || 0);
  }

  async function runInfer(m) {
    if (!S.data) return;
    if (S.inferring) {
      FX.toast("已有推理任务在运行，请等它完成", "info");
      return;
    }
    var ms = modelState(m);
    if (ms.ok === false) {
      FX.toast(MODE_LABEL[m] + " 权重不可用：" + ms.reason, "err", "无法推理");
      return;
    }
    S.inferring = m;
    var btn = FX.$("runbtn") || FX.$("runbtn2");
    if (btn) { btn.disabled = true; btn.classList.add("is-busy"); btn.setAttribute("aria-busy", "true"); }
    try {
      FX.progress.show("提交推理…", 0.05, S.data.name + " · " + MODE_LABEL[m]);
      var j = await FX.post("api/infer", { name: S.data.name, model: m });
      S.activeJob = j.job;
      startPoll();
    } catch (e) {
      S.inferring = null;
      if (btn) { btn.disabled = false; btn.classList.remove("is-busy"); btn.removeAttribute("aria-busy"); }
      FX.progress.show("推理失败", 1, e.message);
      FX.toast("推理失败：" + e.message, "err", MODE_LABEL[m]);
      setTimeout(function () { FX.progress.hide(); }, 4500);
      if (FX.charts) FX.charts.renderProb();
      updateModePanel();
    }
  }

  /* ---------------------------------------------------------- 上传与队列 */
  function upload(file) {
    if (!file) return Promise.resolve();
    // 用 XHR 而不是 fetch：只有 XHR 能拿到上传字节进度，进度条才不会卡在 0%
    FX.progress.show("上传中…", 0, file.name + " · " + FX.fmtSize(file.size));
    return new Promise(function (resolve) {
      var xhr = new XMLHttpRequest();
      xhr.open("POST", "api/upload");
      xhr.setRequestHeader("X-Filename", encodeURIComponent(file.name));
      xhr.upload.onprogress = function (ev) {
        if (!ev.lengthComputable) return;
        var f = Math.max(0, Math.min(1, ev.loaded / ev.total));
        FX.progress.show("上传中…", f,
          file.name + " · " + FX.fmtSize(ev.loaded) + " / " + FX.fmtSize(ev.total));
      };
      xhr.onload = function () {
        var j = {};
        try { j = JSON.parse(xhr.responseText || "{}"); } catch (e) {}
        if (xhr.status < 200 || xhr.status >= 300) {
          var msg = j.error || ("HTTP " + xhr.status);
          FX.progress.show("上传失败", 1, msg);
          FX.toast(msg, "err", "上传失败");
          setTimeout(function () { FX.progress.hide(); }, 5000);
          resolve();
          return;
        }
        S.activeJob = j.job;
        // 上传完成 → 进入分析阶段：进度条由 poll() 按 /api/job 的 progress/stage 驱动
        FX.progress.show("分析中…", 0.01,
          FX.fmtSize(j.size) + " · " + j.seconds + " s · " + j.name);
        startPoll();
        resolve();
      };
      xhr.onerror = function () {
        FX.progress.show("上传失败", 1, "网络错误，服务可能已断开");
        FX.toast("上传失败：网络错误", "err", file.name);
        setTimeout(function () { FX.progress.hide(); }, 5000);
        resolve();
      };
      xhr.send(file);
    });
  }

  async function scan() {
    var btn = FX.$("scanbtn");
    // 连点只发一次请求；按钮宽度由文字占位保持不变，只叠一层转圈
    if (btn && btn.classList.contains("is-busy")) return;
    if (btn) { btn.classList.add("is-busy"); btn.setAttribute("aria-busy", "true"); }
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
    } finally {
      if (btn) { btn.classList.remove("is-busy"); btn.removeAttribute("aria-busy"); }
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
    // 分析阶段：把后端回报的 progress/stage 同步到右下角进度浮层，
    // 否则上传完成后浮层会一直停在「已上传，等待处理… 2%」直到结束
    if (j.state === "queued" || j.state === "running") {
      var frac = Math.max(0.01, Math.min(0.99, j.progress || 0));
      var stage = j.state === "queued"
        ? "排队中…"
        : "分析中 · " + (j.stage || "处理中");
      var detail = (j.name || "") +
        (j.models && j.models.length ? " · " + j.models.join(" + ") : "");
      FX.progress.show(stage, frac, detail);
    }
    if (j.state === "queued") return;
    if (j.state === "running") return;
    if (j.state === "done") {
      var m = j.meta || {};
      S.inferring = null;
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
      S.inferring = null;
      FX.progress.show("处理失败", 1, j.error || "未知错误");
      S.activeJob = null;
      stopPoll();
      FX.toast(j.error || "处理失败", "err", j.name || "");
      setTimeout(function () { FX.progress.hide(); hideJobProgress(); }, 6000);
      updateModePanel();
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

      // 视频下拉：触发器开关、点外部/按 Esc 收起
      var trigger = FX.$("libTrigger");
      if (trigger) trigger.addEventListener("click", function (e) {
        e.stopPropagation();
        toggleLib();
      });
      var pick = FX.$("libPick");
      if (pick) pick.addEventListener("click", function (e) { e.stopPropagation(); });
      document.addEventListener("click", closeLib);
      document.addEventListener("keydown", function (e) {
        if (e.key === "Escape") { closeLib(); return; }
        var pg = FX.$("pg-detect");
        if (!pg || pg.dataset.active !== "true") return;
        var tag = e.target && e.target.tagName;
        if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" ||
            tag === "BUTTON" || tag === "A" || (e.target && e.target.isContentEditable)) return;
        if (e.ctrlKey || e.metaKey || e.altKey) return;
        if (e.key === " ") {
          if (!elVideo || !elVideo.src) return;
          e.preventDefault();
          if (elVideo.paused) elVideo.play().catch(function () {}); else elVideo.pause();
        } else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
          if (!elVideo || !elVideo.src) return;
          e.preventDefault();
          var fps = (S.data && S.data.fps) ? S.data.fps : 30;
          var step = e.shiftKey ? (1 / fps) : 0.5;
          var dur = isFinite(elVideo.duration) ? elVideo.duration : Infinity;
          var nextT = Math.max(0, Math.min(dur, (elVideo.currentTime || 0) + (e.key === "ArrowRight" ? step : -step)));
          seek(nextT);
        } else if (e.key === "[") {
          e.preventDefault();
          jumpEvent(-1);
        } else if (e.key === "]") {
          e.preventDefault();
          jumpEvent(1);
        }
      });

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
        b.addEventListener("click", function () {
          var ms = modelState(b.dataset.mode);
          if (ms.ok === false) {
            FX.toast(MODE_LABEL[b.dataset.mode] + " 权重不可用", "err", ms.reason);
            return;
          }
          setMode(b.dataset.mode);
        });
      });

      FX.bindDropzone(upload);

      var tlProb = FX.$("tlProb");
      if (tlProb) {
        tlProb.addEventListener("click", function (e) {
          var r = tlProb.getBoundingClientRect();
          if (r.width > 0) seek((e.clientX - r.left) / r.width * S.dur);
        });
        tlProb.addEventListener("mousemove", function (e) {
          if (!_tlProbSeries || !_tlProbSeries.points.length) return;
          var r = tlProb.getBoundingClientRect();
          var pct = Math.max(0, Math.min(100, (e.clientX - r.left) / r.width * 100));
          var t = pct / 100 * S.dur;
          var best = _tlProbSeries.points[0], bd = Infinity;
          for (var i = 0; i < _tlProbSeries.points.length; i++) {
            var d = Math.abs(_tlProbSeries.points[i].t - t);
            if (d < bd) { bd = d; best = _tlProbSeries.points[i]; }
          }
          var hit = best.p >= _tlProbSeries.thr;
          var html = '<div class="fx-tl-tip-head"><b>' + best.t.toFixed(2) + " s</b>" +
            '<span class="fx-badge ' + (_tlProbSeries.lowPose ? "is-warn" : (hit ? "is-fall" : "is-ok")) + '">' +
            (_tlProbSeries.lowPose ? "低姿态不可信" : (hit ? "达报警阈值" : "未达阈值")) + "</span></div>" +
            '<div class="fx-tl-tip-meta">' + FX.esc(_tlProbSeries.source) +
            ' 融合概率：<span class="fx-tl-tip-prob' + (_tlProbSeries.lowPose ? " is-warn" : "") + '">' +
            best.p.toFixed(3) + "</span>（阈值 " + _tlProbSeries.thr.toFixed(2) + "）</div>";
          showTlTip(pct, html);
        });
        tlProb.addEventListener("mouseleave", hideTlTip);
      }

      var diagRail = FX.$("diagRail");
      FX.$$("#diagTabs .v3-diag-tab").forEach(function (tab) {
        tab.addEventListener("click", function () {
          var target = tab.dataset.dtab;
          if (diagRail) diagRail.setAttribute("data-dtab", target);
          FX.$$("#diagTabs .v3-diag-tab").forEach(function (x) {
            var on = x === tab;
            x.classList.toggle("on", on);
            x.setAttribute("aria-selected", on ? "true" : "false");
          });
          if (FX.motion && diagRail) {
            var sec = diagRail.querySelector('[data-dsec="' + target + '"]');
            if (sec) FX.motion.stateSwitch(sec);
          }
        });
      });

      loadModelStat();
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
