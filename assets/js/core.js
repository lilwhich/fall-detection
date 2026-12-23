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

  /* ------------------------------------------------------------- 确认弹窗 */
  // 原生 confirm() 在嵌入式预览（沙箱 iframe）里会被静默拦截并直接返回 false，
  // 表现为「点删除没反应」；统一改用页内弹窗，返回 Promise<boolean>。
  FX.confirm = function (opts) {
    opts = opts || {};
    return new Promise(function (resolve) {
      var prevFocus = document.activeElement;
      var mask = document.createElement("div");
      mask.className = "fx-modal-mask";
      mask.innerHTML =
        '<div class="fx-modal" role="dialog" aria-modal="true" aria-labelledby="fxModalTitle" aria-describedby="fxModalBody">' +
          '<div class="fx-modal-title" id="fxModalTitle"></div>' +
          '<div class="fx-modal-body" id="fxModalBody"></div>' +
          '<div class="fx-modal-actions">' +
            '<button type="button" class="fx-btn fx-btn-sm" data-act="cancel"></button>' +
            '<button type="button" class="fx-btn fx-btn-sm is-primary" data-act="ok"></button>' +
          '</div>' +
        '</div>';
      mask.querySelector(".fx-modal-title").textContent = opts.title || "确认操作";
      var body = mask.querySelector(".fx-modal-body");
      body.textContent = opts.message || "";
      if (opts.detail) {
        var det = document.createElement("div");
        det.className = "fx-modal-detail";
        det.textContent = opts.detail;
        body.appendChild(det);
      }
      var btnCancel = mask.querySelector('[data-act="cancel"]');
      var btnOk = mask.querySelector('[data-act="ok"]');
      btnCancel.textContent = opts.cancelText || "取消";
      btnOk.textContent = opts.okText || "确定";
      if (opts.danger) {
        btnOk.classList.remove("is-primary");
        btnOk.classList.add("is-danger");
      }
      var done = false;
      function close(val) {
        if (done) return;
        done = true;
        document.removeEventListener("keydown", onKey, true);
        mask.classList.remove("on");
        setTimeout(function () { mask.remove(); }, 140);
        if (prevFocus && prevFocus.focus) { try { prevFocus.focus(); } catch (e) {} }
        resolve(val);
      }
      function onKey(e) {
        if (e.key === "Escape") {
          e.preventDefault();
          e.stopImmediatePropagation();
          close(false);
        }
      }
      btnCancel.addEventListener("click", function (e) { e.stopPropagation(); close(false); });
      btnOk.addEventListener("click", function (e) { e.stopPropagation(); close(true); });
      mask.addEventListener("click", function (e) {
        if (e.target === mask) { e.stopPropagation(); close(false); }
      });
      document.addEventListener("keydown", onKey, true);
      document.body.appendChild(mask);
      requestAnimationFrame(function () { mask.classList.add("on"); });
      // 破坏性操作默认把焦点放在「取消」上，误按回车不会直接删掉
      btnCancel.focus();
    });
  };

  /* ------------------------------------------------------------- 路由 */
  FX.PAGES = {
    detect:      { title: "视频检测", sub: "上传视频 · 双画布同步骨架 · 五级判定 / 深度模型推理" },
    overview:    { title: "总览墙", sub: "6 列指标标尺 · 暗室监视墙 · 报警事件流" },
    dataset:     { title: "数据集管理", sub: "验收数据集与 1841 帧主从联动浏览器" },
    models:      { title: "模型中心", sub: "权重状态、三列规格矩阵与性能对比" },
    experiments: { title: "实验分析", sub: "交叉验证指标、置信区间与混淆矩阵" },
    settings:    { title: "系统设置", sub: "运行环境、只读依赖检查与规则参数" }
  };

  FX.currentPage = "detect";

  FX.go = function (page, opts) {
    if (!FX.PAGES[page]) page = "detect";
    if (page === FX.currentPage && !(opts && opts.force)) return;
    FX.currentPage = page;

    FX.$$("#nav .fx-nav-item").forEach(function (b) {
      b.classList.toggle("on", b.dataset.p === page);
    });
    var activeSection = null;
    FX.$$(".fx-page").forEach(function (s) {
      var active = s.id === "pg-" + page;
      s.classList.toggle("on", active);
      s.dataset.active = active ? "true" : "false";
      if (active) activeSection = s;
    });

    document.body.classList.toggle("v3-lock-detect", page === "detect");
    FX.$("pageTitle").textContent = FX.PAGES[page].title;
    FX.$("pageSub").textContent = FX.PAGES[page].sub;
    document.title = FX.PAGES[page].title + " · FallGuard 跌倒检测监看台";

    if (location.hash.slice(1) !== page) {
      history.replaceState(null, "", "#" + page);
    }

    if (FX.motion && activeSection && !(opts && opts.skipAnim)) {
      FX.motion.enterView(activeSection);
    }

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

  /* ------------------------------------------------------------- 模型状态查询（在途去重） */
  var _modelsInflight = null;
  FX.getModels = function () {
    if (_modelsInflight) return _modelsInflight;
    _modelsInflight = FX.api("api/models").then(function (j) {
      if (j && j.models) FX.state.modelStat = j.models;
      _modelsInflight = null;
      return j;
    }, function (e) {
      _modelsInflight = null;
      throw e;
    });
    return _modelsInflight;
  };

  /* ------------------------------------------------------------- 底部遥测三引擎灯 */
  FX.updateEngineTally = function () {
    function paint(id, ok, text) {
      var el = FX.$(id);
      if (!el) return;
      var dot = el.querySelector(".v3-eng-dot");
      if (dot) {
        dot.classList.toggle("is-ok", ok === true);
        dot.classList.toggle("is-bad", ok === false);
      }
      el.setAttribute("title", text);
    }
    FX.getModels().then(function (j) {
      var m = (j && j.models) || {};
      var mlpOk = !!(m.mlp && m.mlp.available);
      var tcnOk = !!(m.tcn && m.tcn.available);
      paint("engRule", true, "规则引擎：就绪");
      paint("engMlp", mlpOk, "MLP：" + (mlpOk ? "权重就绪" : "权重缺失"));
      paint("engTcn", tcnOk, "TCN：" + (tcnOk ? "权重就绪" : "权重缺失"));
    }).catch(function () {
      paint("engRule", true, "规则引擎：就绪");
      paint("engMlp", false, "MLP：状态未知");
      paint("engTcn", false, "TCN：状态未知");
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
