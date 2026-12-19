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

    // 3) 底部遥测三引擎状态灯与微动效绑定
    FX.updateEngineTally();
    if (FX.motion) FX.motion.bindHover(".fx-btn.is-primary");

    // 4) 初始页面（默认直入 #detect 视频检测主舞台，保留 #detect,tcn,2 等深链接）
    function parseHash() {
      var parts = (location.hash || "").replace("#", "").split(",");
      return {
        page: parts[0] || "detect",
        mode: (parts[1] || "").toLowerCase(),
        vid: parts[2] ? decodeURIComponent(parts[2]) : ""
      };
    }

    function applyHash() {
      var h = parseHash();
      if (!FX.PAGES[h.page]) h.page = "detect";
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
