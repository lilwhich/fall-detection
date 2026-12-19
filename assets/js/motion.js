/* ============================================================================
   motion.js · Anime.js v4 克制微动效封装
   硬约束：
     - 单次动画 ≤300ms
     - 缓动只用 outCubic / outQuart / outExpo / outQuad
     - 禁止弹跳、整页淡入、装饰性循环、明细行入场动画
     - 严格尊重 prefers-reduced-motion: reduce（开启时全部动效直接跳过）
   ========================================================================== */
(function (global) {
  "use strict";

  var FX = global.FX = global.FX || {};

  function reduced() {
    return !!(global.matchMedia && global.matchMedia("(prefers-reduced-motion: reduce)").matches);
  }

  function hasAnime() {
    return !reduced() && global.anime && typeof global.anime.animate === "function";
  }

  FX.motion = {
    /* 1) 顶层区块错峰入场（仅作用于 .v3-pane-anim，明细行和数据区严禁动画） */
    enterView: function (sectionEl) {
      if (!hasAnime() || !sectionEl) return;
      var panes = Array.prototype.slice.call(sectionEl.querySelectorAll(".v3-pane-anim"));
      if (!panes.length) return;
      try {
        global.anime.animate(panes, {
          opacity: [0.78, 1],
          translateY: [6, 0],
          duration: 210,
          delay: global.anime.stagger(28, { start: 0 }),
          ease: "outCubic"
        });
      } catch (e) {}
    },

    /* 2) 状态切换与报警出现过渡 */
    stateSwitch: function (el) {
      if (!hasAnime() || !el) return;
      try {
        global.anime.animate(el, {
          opacity: [0.65, 1],
          translateY: [-3, 0],
          duration: 180,
          ease: "outQuart"
        });
      } catch (e) {}
    },

    alertIn: function (el) {
      if (!hasAnime() || !el) return;
      try {
        global.anime.animate(el, {
          opacity: [0, 1],
          translateY: [-4, 0],
          duration: 190,
          ease: "outExpo"
        });
      } catch (e) {}
    },

    /* 3) 时间轴拖动 / 事件跳转时的游标与报警标记单次反馈 */
    timelineSeek: function (phEl) {
      if (!hasAnime() || !phEl) return;
      try {
        global.anime.animate(phEl, {
          scaleY: [1.18, 1],
          duration: 140,
          ease: "outQuad"
        });
      } catch (e) {}
    },

    pulseMarker: function (markerEl) {
      if (!hasAnime() || !markerEl) return;
      try {
        global.anime.animate(markerEl, {
          scaleX: [2.2, 1],
          duration: 200,
          ease: "outQuart"
        });
      } catch (e) {}
    },

    /* 4) 主控按钮悬停微反馈（克制 1px 位移，无弹跳） */
    bindHover: function (selector) {
      if (!hasAnime()) return;
      FX.$$(selector || ".fx-btn.is-primary").forEach(function (el) {
        el.addEventListener("mouseenter", function () {
          if (reduced() || el.disabled) return;
          try { global.anime.animate(el, { translateY: [0, -1], duration: 110, ease: "outQuad" }); } catch (e) {}
        });
        el.addEventListener("mouseleave", function () {
          if (reduced()) return;
          try { global.anime.animate(el, { translateY: 0, duration: 110, ease: "outQuad" }); } catch (e) {}
        });
      });
    }
  };
})(window);
