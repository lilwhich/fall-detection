/* ============================================================================
   core.js · 共享状态、HTTP 封装、提示、路由、侧边栏
   无框架、无构建；所有模块挂在 window.FX 下，加载顺序 core → charts → detect
   → pages → boot。
   ========================================================================== */
(function (global) {
  "use strict";

  var FX = global.FX = global.FX || {};

  /* ------------------------------------------------------------- 基础工具 */
  FX.$ = function (id) { return document.getElementById(id); };
  FX.$$ = function (sel, root) { return Array.prototype.slice.call((root || document).querySelectorAll(sel)); };

  FX.esc = function (s) {
    return String(s === null || s === undefined ? "" : s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  };

  FX.pct = function (v, d) {
    if (v === null || v === undefined || isNaN(v)) return "—";
    return (v * 100).toFixed(d === undefined ? 1 : d) + "%";
  };

  FX.num = function (v, d, fallback) {
    if (v === null || v === undefined || v === "" || isNaN(v)) return fallback === undefined ? "—" : fallback;
    return Number(v).toFixed(d === undefined ? 2 : d);
  };

  FX.fmtSec = function (s) {
    if (s === null || s === undefined || isNaN(s)) return "—";
    return Number(s).toFixed(2) + " s";
  };

  FX.fmtSize = function (n) {
    if (!n) return "—";
    return n > 1048576 ? (n / 1048576).toFixed(1) + " MB" : Math.round(n / 1024) + " KB";
  };

  FX.sleep = function (ms) { return new Promise(function (r) { setTimeout(r, ms); }); };

  /* ------------------------------------------------------------- 状态 */
  FX.state = {
    LIST: [],          // /api/videos 的视频列表
    data: null,        // 当前视频的 demo JSON
    frames: [],        // 逐帧 trace
    dur: 1,
    cur: null,         // 当前视频 id
    view: "feature",   // feature | sidebyside
    MODE: "rule",      // rule | mlp | tcn
    activeJob: null,
    pollTimer: null,
    inferring: null,    // 正在提交/运行的模型名，防止重复提交
    modelStat: null,
    acceptance: null,
    experiments: null,
    system: null
  };

  /* ------------------------------------------------------------- HTTP */
  FX.api = function (path, opts) {
    return fetch(path, opts || {}).then(function (r) {
      return r.json().catch(function () { return {}; }).then(function (j) {
        if (!r.ok) {
          var err = new Error(j.error || j.hint || ("HTTP " + r.status));
          err.status = r.status;
          err.payload = j;
          throw err;
        }
        return j;
      });
    });
  };

  FX.post = function (path, body) {
    return FX.api(path, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body || {})
    });
  };

  /* ------------------------------------------------------------- 提示 */
  FX.toast = function (msg, kind, title) {
    var box = FX.$("toasts");
    if (!box) return;
    var div = document.createElement("div");
    div.className = "fx-toast is-" + (kind || "info");
    var icon = kind === "err" ? "i-alert" : (kind === "ok" ? "i-check" : "i-clock");
    div.innerHTML =
      '<svg class="fx-ico" style="margin-top:1px"><use href="#' + icon + '"/></svg>' +
      '<div>' + (title ? "<b>" + FX.esc(title) + "</b><br>" : "") + FX.esc(msg) + "</div>";
    box.appendChild(div);
    setTimeout(function () {
      div.style.transition = "opacity .25s";
      div.style.opacity = "0";
      setTimeout(function () { div.remove(); }, 260);
    }, kind === "err" ? 6000 : 3800);
  };

  /* ------------------------------------------------------------- 进度浮层 */
  FX.progress = {
    show: function (stage, frac, msg) {
      var el = FX.$("prog");
      if (!el) return;
      el.classList.add("on");
      FX.$("pstage").textContent = stage || "处理中…";
      FX.$("ppct").textContent = Math.round((frac || 0) * 100) + "%";
      FX.$("pbar").style.width = Math.max(0, Math.min(100, (frac || 0) * 100)) + "%";
      FX.$("pmsg").textContent = msg || "";
    },
    hide: function () {
      var el = FX.$("prog");
      if (el) el.classList.remove("on");
    }
  };

  /* ------------------------------------------------------------- 路由 */
  FX.PAGES = {
    overview:    { title: "系统总览", sub: "运行状态与最近检测记录" },
    detect:      { title: "视频检测", sub: "上传视频 · 骨架提取 · 五级判定 / 深度模型推理" },
    dataset:     { title: "数据集管理", sub: "验收数据集与逐帧指标" },
    models:      { title: "模型中心", sub: "权重状态、结构与性能对比" },
    experiments: { title: "实验分析", sub: "交叉验证指标与混淆矩阵" },
    settings:    { title: "系统设置", sub: "运行环境与依赖状态" }
  };

  FX.currentPage = "overview";

  FX.go = function (page, opts) {
    if (!FX.PAGES[page]) page = "overview";
    if (page === FX.currentPage && !(opts && opts.force)) {
      FX.closeSidebar();
      return;
    }
    FX.currentPage = page;

    FX.$$("#nav .fx-nav-item").forEach(function (b) {
      b.classList.toggle("on", b.dataset.p === page);
    });
    FX.$$(".fx-page").forEach(function (s) {
      var active = s.id === "pg-" + page;
      s.classList.toggle("on", active);
      s.dataset.active = active ? "true" : "false";
    });

    FX.$("pageTitle").textContent = FX.PAGES[page].title;
    FX.$("pageSub").textContent = FX.PAGES[page].sub;
    document.title = FX.PAGES[page].title + " · 跌倒检测平台";

    FX.closeSidebar();
    if (location.hash.slice(1) !== page) {
      history.replaceState(null, "", "#" + page);
    }

    // 页面首次展示时才取数 / 画图（隐藏容器宽度为 0，画不出正确尺寸）
    if (page === "detect") {
      requestAnimationFrame(function () {
        if (global.FX.charts) FX.charts.renderAll();
        if (global.FX.detect) FX.detect.refreshView();
      });
    } else if (page === "overview") {
      if (global.FX.pages) FX.pages.loadOverview();
    } else if (page === "dataset") {
      if (global.FX.pages) FX.pages.loadDataset();
    } else if (page === "models") {
      if (global.FX.pages) FX.pages.loadModels();
    } else if (page === "experiments") {
      if (global.FX.pages) FX.pages.loadExperiments();
    } else if (page === "settings") {
      if (global.FX.pages) FX.pages.loadSettings();
    }
  };

  /* ------------------------------------------------------------- 侧边栏 */
  var sideTipTimer = null;

  FX.hideSideTip = function () {
    if (sideTipTimer) { clearTimeout(sideTipTimer); sideTipTimer = null; }
    var tip = FX.$("sideTip");
    if (tip) tip.hidden = true;
  };

  FX.syncSidebarA11y = function () {
    var btn = FX.$("sidebarToggle");
    if (!btn) return;
    var collapsed = document.body.classList.contains("fx-collapsed");
    var label = collapsed ? "展开侧边栏" : "折叠侧边栏";
    btn.setAttribute("aria-expanded", collapsed ? "false" : "true");
    btn.setAttribute("aria-label", label);
    btn.setAttribute("title", label);
    btn.dataset.tip = label;
    if (!collapsed) FX.hideSideTip();
  };

  FX.applySidebarForViewport = function () {
    var side = FX.$("sidebar"), scrim = FX.$("sideScrim");
    if (global.innerWidth < 900) {
      if (side && side.classList.contains("open")) {
        document.body.classList.remove("fx-collapsed");
      } else {
        document.body.classList.add("fx-collapsed");
        if (scrim) scrim.classList.remove("on");
      }
    } else {
      if (side) side.classList.remove("open");
      if (scrim) scrim.classList.remove("on");
      var saved = false;
      try { saved = localStorage.getItem("fx-collapsed") === "1"; } catch (e) {}
      document.body.classList.toggle("fx-collapsed", saved);
    }
    FX.syncSidebarA11y();
  };

  FX.closeSidebar = function () {
    var side = FX.$("sidebar"), scrim = FX.$("sideScrim");
    if (side) side.classList.remove("open");
    if (scrim) scrim.classList.remove("on");
    if (global.innerWidth < 900) {
      document.body.classList.add("fx-collapsed");
    }
    FX.syncSidebarA11y();
  };

  FX.toggleSidebar = function () {
    FX.hideSideTip();
    if (global.innerWidth < 900) {
      var side = FX.$("sidebar"), scrim = FX.$("sideScrim");
      var open = !(side && side.classList.contains("open"));
      if (side) side.classList.toggle("open", open);
      if (scrim) scrim.classList.toggle("on", open);
      document.body.classList.toggle("fx-collapsed", !open);
      FX.syncSidebarA11y();
    } else {
      document.body.classList.toggle("fx-collapsed");
      try { localStorage.setItem("fx-collapsed", document.body.classList.contains("fx-collapsed") ? "1" : "0"); } catch (e) {}
      FX.syncSidebarA11y();
      // 侧栏宽度变化后图表需要重新量尺寸
      setTimeout(function () { if (global.FX.charts) FX.charts.renderAll(); }, 220);
    }
  };

  FX.bindSidebarTooltip = function () {
    var tip = FX.$("sideTip");
    if (!tip) return;
    FX.$$("#sidebar [data-tip]").forEach(function (el) {
      function show() {
        if (!document.body.classList.contains("fx-collapsed")) return;
        var text = el.dataset.tip;
        if (!text) return;
        FX.hideSideTip();
        sideTipTimer = setTimeout(function () {
          if (!document.body.classList.contains("fx-collapsed")) return;
          var r = el.getBoundingClientRect();
          tip.textContent = text;
          tip.style.left = Math.round(r.right + 8) + "px";
          tip.style.top = Math.round(r.top + r.height / 2) + "px";
          tip.hidden = false;
        }, 300);
      }
      el.addEventListener("mouseenter", show);
      el.addEventListener("mouseleave", FX.hideSideTip);
      el.addEventListener("blur", FX.hideSideTip);
      el.addEventListener("click", FX.hideSideTip);
    });
  };

  FX.updateSidebarEngines = function () {
    function paint(id, ok, text) {
      var el = FX.$(id);
      if (!el) return;
      var dot = el.querySelector(".fx-eng-dot");
      if (dot) {
        dot.classList.toggle("is-ok", ok === true);
        dot.classList.toggle("is-bad", ok === false);
      }
      el.setAttribute("title", text);
    }
    fetch("api/models", { cache: "no-store" }).then(function (r) {
      if (!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    }).then(function (j) {
      var m = (j && j.models) || {};
      var mlpOk = !!(m.mlp && m.mlp.available);
      var tcnOk = !!(m.tcn && m.tcn.available);
      paint("engRule", true, "规则引擎：就绪");
      paint("engMlp", mlpOk, "MLP：" + (mlpOk ? "权重就绪" : "权重缺失"));
      paint("engTcn", tcnOk, "TCN：" + (tcnOk ? "权重就绪" : "权重缺失"));
      var mini = FX.$("engMiniDot");
      if (mini) {
        var allOk = mlpOk && tcnOk;
        mini.classList.toggle("is-ok", allOk);
        mini.classList.toggle("is-bad", !allOk);
      }
      var st = FX.$("sideStatus");
      if (st) {
        st.dataset.tip = "规则:就绪 · MLP:" + (mlpOk ? "就绪" : "缺失") + " · TCN:" + (tcnOk ? "就绪" : "缺失") + " · v2.1.0";
      }
    }).catch(function () {
      paint("engRule", true, "规则引擎：就绪");
      paint("engMlp", false, "MLP：状态未知");
      paint("engTcn", false, "TCN：状态未知");
      var mini = FX.$("engMiniDot");
      if (mini) {
        mini.classList.remove("is-ok");
        mini.classList.add("is-bad");
      }
      var st = FX.$("sideStatus");
      if (st) st.dataset.tip = "规则:就绪 · 深度模型状态未获取 · v2.1.0";
    });
  };

  /* ------------------------------------------------------------- 顶栏状态 */
  FX.topState = function (ok, text) {
    var el = FX.$("topState");
    if (!el) return;
    el.classList.toggle("is-ok", !!ok);
    el.classList.toggle("is-bad", !ok);
    el.innerHTML = '<i class="fx-dot"></i><b>' + FX.esc(text) + "</b>";
  };

  FX.topModel = function (label) {
    var el = FX.$("topModel");
    if (el) el.innerHTML = '<svg class="fx-ico fx-ico-sm"><use href="#i-wave"/></svg><b>' + FX.esc(label) + "</b>";
  };

  FX.startPing = function () {
    function once() {
      fetch("api/ping", { cache: "no-store" }).then(function (r) {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      }).then(function (j) {
        FX.topState(true, "服务在线");
        var foot = FX.$("kStateFoot");
        if (foot) foot.textContent = "服务在线 · 视频库 " + (j.videos || 0) + " 段";
      }).catch(function () {
        FX.topState(false, "服务离线");
        var foot = FX.$("kStateFoot");
        if (foot) foot.textContent = "无法连接本地服务";
      });
    }
    once();
    setInterval(once, 8000);
  };

  /* ------------------------------------------------------------- 全局错误兜底 */
  // 页面出错时不留白屏：把错误摊到界面上，同时写进 data-fx-error 供自动化检查
  global.addEventListener("error", function (e) {
    var msg = (e && e.message) || "未知脚本错误";
    document.body.setAttribute("data-fx-error", msg);
    if (FX.toast) FX.toast(msg, "err", "页面脚本出错");
  });
  global.addEventListener("unhandledrejection", function (e) {
    var r = e && e.reason;
    var msg = (r && (r.message || r)) || "未处理的 Promise 异常";
    document.body.setAttribute("data-fx-error", String(msg));
  });

  /* ------------------------------------------------------------- 拖拽上传 */
  FX.bindDropzone = function (onFiles) {
    var depth = 0, mask = FX.$("dropmask");
    if (!mask) return;
    global.addEventListener("dragenter", function (e) { e.preventDefault(); depth++; mask.classList.add("on"); });
    global.addEventListener("dragover", function (e) { e.preventDefault(); });
    global.addEventListener("dragleave", function (e) {
      e.preventDefault();
      depth = Math.max(0, depth - 1);
      if (!depth) mask.classList.remove("on");
    });
    global.addEventListener("drop", function (e) {
      e.preventDefault();
      depth = 0;
      mask.classList.remove("on");
      var files = Array.prototype.slice.call((e.dataTransfer && e.dataTransfer.files) || []);
      files = files.filter(function (f) {
        return (f.type && f.type.indexOf("video/") === 0) || /\.(mp4|avi|mov|mkv|webm|m4v)$/i.test(f.name);
      });
      if (!files.length) { FX.toast("拖入的文件不是受支持的视频格式", "err", "无法上传"); return; }
      files.forEach(onFiles);
    });
  };
})(window);
