/* ============================================================================
   boot.js · 启动序列（必须最后加载）
   顺序：图表 → 检测工作台（拉视频库）→ 各页 → 路由 → 侧边栏 → 心跳
   ========================================================================== */
(function (global) {
  "use strict";

  var FX = global.FX;

  function start() {
    // 1) 组件初始化
    FX.charts.init();
    FX.detect.init();
    FX.pages.init();

    // 2) 路由
    FX.$$("#nav .fx-nav-item").forEach(function (b) {
      b.addEventListener("click", function () { FX.go(b.dataset.p); });
    });

    // 3) 侧边栏（<900px 默认折叠为 56px 图标栏；>=900px 恢复上次桌面偏好）
    var toggle = FX.$("sidebarToggle");
    if (toggle) toggle.addEventListener("click", FX.toggleSidebar);
    var scrim = FX.$("sideScrim");
    if (scrim) scrim.addEventListener("click", FX.closeSidebar);
    FX.applySidebarForViewport();
    FX.bindSidebarTooltip();
    FX.updateSidebarEngines();
    var mql = global.matchMedia ? global.matchMedia("(max-width: 899px)") : null;
    if (mql) {
      var onBp = function () { FX.applySidebarForViewport(); };
      if (mql.addEventListener) mql.addEventListener("change", onBp);
      else if (mql.addListener) mql.addListener(onBp);
    }

    global.addEventListener("keydown", function (e) {
      if (e.key === "Escape") FX.closeSidebar();
    });

    // 4) 初始页面（支持 #detect,tcn,2 这种「页 + 模式 + 视频」直达锚点）
    function parseHash() {
      var parts = (location.hash || "").replace("#", "").split(",");
      return {
        page: parts[0] || "overview",
        mode: (parts[1] || "").toLowerCase(),
        vid: parts[2] ? decodeURIComponent(parts[2]) : ""
      };
    }

    function applyHash() {
      var h = parseHash();
      if (!FX.PAGES[h.page]) h.page = "overview";
      FX.go(h.page, { force: true });
      if (h.vid) {
        FX.detect.select(h.vid).then(function () {
          if (h.mode) FX.detect.setMode(h.mode);
        }).catch(function () {});
      } else if (h.mode) {
        FX.detect.setMode(h.mode);
      }
      if (h.page === "detect") {
        setTimeout(function () { if (FX.charts) FX.charts.renderAll(); }, 120);
      }
    }

    applyHash();
    global.addEventListener("hashchange", applyHash);

    // 5) 心跳
    FX.startPing();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", start);
  } else {
    start();
  }
})(window);
