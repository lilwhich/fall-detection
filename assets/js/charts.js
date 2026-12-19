/* ============================================================================
   charts.js · 轻量 SVG 图表（无第三方图表库）
   - 坐标轴刻度 + 单位、阈值虚线、事件标记、时间游标、悬停读数
   - 两条 API：单指标折线（逐帧）、多序列概率曲线（三分类）
   - 尺寸由 CSS 决定，脚本量完再画，窗口变化时重绘
   ========================================================================== */
(function (global) {
  "use strict";

  var FX = global.FX = global.FX || {};
  var NS = "http://www.w3.org/2000/svg";

  function el(name, attrs) {
    var n = document.createElementNS(NS, name);
    for (var k in attrs) {
      if (Object.prototype.hasOwnProperty.call(attrs, k)) n.setAttribute(k, attrs[k]);
    }
    return n;
  }

  function txt(x, y, s, cls, anchor) {
    var t = el("text", { x: x, y: y, "class": cls || "fx-axis-text" });
    if (anchor) t.setAttribute("text-anchor", anchor);
    t.textContent = s;
    return t;
  }

  function pickStep(dur) {
    if (dur <= 1.2) return 0.2;
    if (dur <= 3) return 0.5;
    if (dur <= 6) return 1;
    if (dur <= 12) return 2;
    if (dur <= 30) return 5;
    return 10;
  }

  function niceMax(v) {
    if (!isFinite(v) || v <= 0) return 1;
    var p = Math.pow(10, Math.floor(Math.log10(v)));
    var n = v / p;
    var m = n <= 1 ? 1 : n <= 1.5 ? 1.5 : n <= 2 ? 2 : n <= 3 ? 3 : n <= 5 ? 5 : 10;
    return m * p;
  }

  function makeTip(chartBox) {
    var tip = document.createElement("div");
    tip.className = "fx-chart-tip";
    chartBox.appendChild(tip);
    return tip;
  }

  function placeTip(tip, chartBox, host, x, y) {
    var cb = chartBox.getBoundingClientRect();
    var hb = host.getBoundingClientRect();
    var left = (hb.left - cb.left) + x;
    var top = (hb.top - cb.top) + y - 8;
    tip.style.left = Math.max(6, left) + "px";
    tip.style.top = Math.max(2, top) + "px";
    tip.classList.add("on");
  }

  /* ======================================================== 单指标折线 */
  function MetricChart(host) {
    this.host = host;
    this.cfg = {
      key: host.dataset.key,
      unit: host.dataset.unit || "",
      max: host.dataset.max ? parseFloat(host.dataset.max) : null,
      thr: host.dataset.thr ? parseFloat(host.dataset.thr) : null,
      digits: host.dataset.digits ? parseInt(host.dataset.digits, 10) : 2
    };
    this.chartBox = host.closest(".fx-chart") || host;
    this.tip = makeTip(this.chartBox);
    this.svg = null;
    this.cursor = null;
    this.dot = null;
    this.frames = [];
    this.dur = 1;
    this.events = [];
    this.geom = null;
    this._bindHover();
  }

  MetricChart.prototype._bindHover = function () {
    var self = this;
    this.host.addEventListener("mousemove", function (e) {
      if (!self.geom || !self.frames.length) return;
      var hb = self.host.getBoundingClientRect();
      var x = e.clientX - hb.left;
      var t = self.geom.invX(x);
      var f = nearestFrame(self.frames, t);
      if (!f) return;
      var val = f[self.cfg.key];
      var label = val === null || val === undefined || !isFinite(val)
        ? "无数据（该帧未检出姿态）"
        : fmtVal(val, self.cfg.digits) + self.cfg.unit;
      self.tip.innerHTML = "<b>" + f.t.toFixed(2) + " s</b> · " + label +
        "<br><span style='opacity:.75'>" + (f.state || "") + "</span>";
      placeTip(self.tip, self.chartBox, self.host, self.geom.x(f.t), self.geom.y(
        isFinite(val) ? val : 0
      ));
    });
    this.host.addEventListener("mouseleave", function () { self.tip.classList.remove("on"); });
  };

  MetricChart.prototype.render = function (frames, dur, events) {
    this.frames = frames || [];
    this.dur = dur > 0 ? dur : 1;
    this.events = events || [];

    var W = Math.max(180, Math.round(this.host.clientWidth || 280));
    this.host.innerHTML = "";
    var svg = el("svg", { viewBox: "0 0 " + W + " 76", width: W, height: 76, role: "img" });
    this.host.appendChild(svg);
    var H = Math.round(svg.getBoundingClientRect().height) || 76;

    var self = this;
    var vals = this.frames.map(function (f) { return f[self.cfg.key]; })
      .filter(function (v) { return v !== null && v !== undefined && isFinite(v); });
    var peak = vals.length ? Math.max.apply(null, vals) : null;

    if (!vals.length) {
      svg.appendChild(txt(10, 20, "该视频没有可用的 " + this.cfg.key + " 数据", "fx-axis-text"));
      this.svg = svg;
      this.geom = null;
      this.cursor = this.dot = null;
      var label = closestPeak(this.chartBox);
      if (label) label.textContent = "无数据";
      return;
    }

    var pad = { l: 40, r: 10, t: 12, b: 18 };
    var iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
    // 有物理上界的指标（髋高 0~1、角度 0~90）用固定上限；其余按峰值自适应，
    // 同时保证阈值线不被顶到图外
    var ymax = this.cfg.max || Math.max(niceMax(peak * 1.15), (this.cfg.thr || 0) * 1.25);
    var xs = function (t) { return pad.l + Math.min(1, Math.max(0, t / self.dur)) * iw; };
    var ys = function (v) { return pad.t + ih * (1 - Math.min(1, Math.max(0, v / ymax))); };
    this.geom = {
      xs: xs, ys: ys, iw: iw, pad: pad, ymax: ymax,
      x: xs,
      y: ys,
      invX: function (px) { return Math.min(self.dur, Math.max(0, (px - pad.l) / iw * self.dur)); }
    };

    // 网格 + 纵轴刻度
    var g = el("g");
    for (var i = 0; i <= 4; i++) {
      var y = pad.t + ih * i / 4;
      g.appendChild(el("line", {
        x1: pad.l, y1: y, x2: pad.l + iw, y2: y,
        "class": i === 4 ? "fx-axis-line" : "fx-grid-line"
      }));
      var v = ymax * (1 - i / 4);
      g.appendChild(txt(pad.l - 6, y + 3.2, fmtTick(v, ymax), "fx-axis-text", "end"));
    }

    // 单位
    if (this.cfg.unit) g.appendChild(txt(pad.l - 32, pad.t - 2, this.cfg.unit, "fx-axis-text"));

    // 横轴刻度
    var step = pickStep(this.dur);
    for (var t = 0; t <= this.dur + 1e-6; t += step) {
      var x = xs(t);
      g.appendChild(el("line", { x1: x, y1: pad.t, x2: x, y2: pad.t + ih, "class": "fx-grid-line", opacity: .55 }));
      g.appendChild(txt(x, H - 5, (step >= 1 ? t.toFixed(0) : t.toFixed(1)) + "s", "fx-axis-text", "middle"));
    }

    // 阈值
    if (this.cfg.thr !== null && this.cfg.thr <= ymax) {
      g.appendChild(el("line", {
        x1: pad.l, y1: ys(this.cfg.thr), x2: pad.l + iw, y2: ys(this.cfg.thr),
        "class": "fx-thr-line"
      }));
      g.appendChild(txt(pad.l + iw - 2, ys(this.cfg.thr) - 3,
        "阈值 " + this.cfg.thr, "fx-axis-text", "end"));
    }

    // 事件竖线
    this.events.forEach(function (e) {
      g.appendChild(el("line", {
        x1: xs(e.t), y1: pad.t, x2: xs(e.t), y2: pad.t + ih,
        "class": "fx-ev-line"
      }));
    });

    // 折线（缺失段断开，不插值）
    var d = "", started = false, pts = 0;
    this.frames.forEach(function (f) {
      var v = f[self.cfg.key];
      if (v === null || v === undefined || !isFinite(v)) { started = false; return; }
      var px = xs(f.t), py = ys(v);
      d += (started ? " L" : " M") + px.toFixed(1) + " " + py.toFixed(1);
      started = true;
      pts += 1;
    });
    if (d) g.appendChild(el("path", {
      d: d.trim(), "class": "fx-series", stroke: "var(--fx-brand-ink)",
      "data-series": self.cfg.key || "metric", "data-points": String(pts)
    }));

    // 游标
    this.cursor = el("line", { x1: pad.l, y1: pad.t, x2: pad.l, y2: pad.t + ih, "class": "fx-cursor" });
    this.dot = el("circle", { cx: pad.l, cy: pad.t, r: 2.8, "class": "fx-cursor-dot" });
    g.appendChild(this.cursor);
    g.appendChild(this.dot);

    // 命中区
    var hit = el("rect", { x: pad.l, y: pad.t, width: iw, height: ih, "class": "fx-hit" });
    g.appendChild(hit);
    svg.appendChild(g);
    this.svg = svg;

    var peakLabel = closestPeak(this.chartBox);
    if (peakLabel) peakLabel.textContent = "峰值 " + fmtVal(peak, this.cfg.digits) + this.cfg.unit;
  };

  MetricChart.prototype.setCursor = function (t) {
    if (!this.geom || !this.cursor) return;
    var x = this.geom.x(t);
    this.cursor.setAttribute("x1", x);
    this.cursor.setAttribute("x2", x);
    var f = nearestFrame(this.frames, t);
    var v = f ? f[this.cfg.key] : null;
    if (v !== null && v !== undefined && isFinite(v)) {
      this.dot.setAttribute("cx", x);
      this.dot.setAttribute("cy", this.geom.y(v));
      this.dot.style.opacity = "1";
    } else {
      this.dot.style.opacity = "0";
    }
  };

  /* ======================================================== 概率曲线 */
  function ProbChart(host) {
    this.host = host;
    this.chartBox = host.closest(".fx-chart") || host;
    this.tip = makeTip(this.chartBox);
    this.data = null;
    this.frames = [];
    this.dur = 1;
    this.geom = null;
    this.cursor = null;
    var self = this;
    host.addEventListener("mousemove", function (e) {
      if (!self.data || !self.geom) return;
      var hb = self.host.getBoundingClientRect();
      var t = self.geom.invX(e.clientX - hb.left);
      var i = idxAt(self.data.times, t);
      if (i < 0) return;
      var p = self.data.probs[i];
      self.tip.innerHTML =
        "<b>" + self.data.times[i].toFixed(2) + " s</b><br>" +
        "正常 <b>" + p[0].toFixed(3) + "</b><br>" +
        "跌倒 <b>" + p[1].toFixed(3) + "</b><br>" +
        "躺下 <b>" + p[2].toFixed(3) + "</b>";
      placeTip(self.tip, self.chartBox, self.host, self.geom.x(self.data.times[i]), self.geom.y(p[1]));
    });
    host.addEventListener("mouseleave", function () { self.tip.classList.remove("on"); });
  }

  ProbChart.prototype.render = function (dl, dur) {
    this.host.innerHTML = "";
    this.data = null;
    this.geom = null;
    this.cursor = null;

    if (!dl || !dl.probs || !dl.probs.length) return false;

    this.data = dl;
    var W = Math.max(220, Math.round(this.host.clientWidth || 360));
    var svg = el("svg", { viewBox: "0 0 " + W + " 92", width: W, height: 92, role: "img" });
    this.host.appendChild(svg);
    var H = Math.round(svg.getBoundingClientRect().height) || 92;

    var self = this;
    var tmax = dl.times[dl.times.length - 1] || dur || 1;
    var pad = { l: 34, r: 10, t: 12, b: 20 };
    var iw = W - pad.l - pad.r, ih = H - pad.t - pad.b;
    var xs = function (t) { return pad.l + Math.min(1, Math.max(0, t / tmax)) * iw; };
    var ys = function (v) { return pad.t + ih * (1 - Math.min(1, Math.max(0, v))); };
    this.geom = {
      x: xs, y: ys, invX: function (px) { return Math.min(tmax, Math.max(0, (px - pad.l) / iw * tmax)); }
    };

    var g = el("g");
    for (var i = 0; i <= 4; i++) {
      var y = pad.t + ih * i / 4;
      g.appendChild(el("line", {
        x1: pad.l, y1: y, x2: pad.l + iw, y2: y,
        "class": i === 4 ? "fx-axis-line" : "fx-grid-line"
      }));
      g.appendChild(txt(pad.l - 6, y + 3.2, (1 - i / 4).toFixed(2), "fx-axis-text", "end"));
    }
    g.appendChild(txt(pad.l - 30, pad.t - 2, "p", "fx-axis-text"));

    var step = pickStep(tmax);
    for (var t = 0; t <= tmax + 1e-6; t += step) {
      g.appendChild(txt(xs(t), H - 6, (step >= 1 ? t.toFixed(0) : t.toFixed(1)) + "s", "fx-axis-text", "middle"));
    }

    // 报警区间底纹
    (dl.events || []).forEach(function (e) {
      g.appendChild(el("rect", {
        x: xs(e.t_start), y: pad.t,
        width: Math.max(1.5, xs(e.t_end) - xs(e.t_start)), height: ih,
        fill: "var(--fx-chart-ev-fill)"
      }));
      g.appendChild(el("line", {
        x1: xs(e.t_start), y1: pad.t, x2: xs(e.t_start), y2: pad.t + ih,
        "class": "fx-ev-line"
      }));
    });

    // 阈值
    g.appendChild(el("line", {
      x1: pad.l, y1: ys(dl.thr), x2: pad.l + iw, y2: ys(dl.thr), "class": "fx-thr-line"
    }));
    g.appendChild(txt(pad.l + iw - 2, ys(dl.thr) - 3, "报警阈值 p≥" + dl.thr, "fx-axis-text", "end"));

    var series = [
      { idx: 0, color: "var(--fx-ok)", name: "正常活动" },
      { idx: 1, color: "var(--fx-fall)", name: "跌倒" },
      { idx: 2, color: "var(--fx-warn)", name: "主动躺下" }
    ];
    series.forEach(function (s) {
      var d = "";
      dl.probs.forEach(function (p, k) {
        d += (k ? " L" : "M") + xs(dl.times[k]).toFixed(1) + " " + ys(p[s.idx]).toFixed(1);
      });
      g.appendChild(el("path", {
        d: d, "class": "fx-series", stroke: s.color, "stroke-width": 1.6,
        "data-series": String(s.idx), "data-points": String(dl.probs.length)
      }));
    });

    this.cursor = el("line", { x1: pad.l, y1: pad.t, x2: pad.l, y2: pad.t + ih, "class": "fx-cursor" });
    g.appendChild(this.cursor);
    g.appendChild(el("rect", { x: pad.l, y: pad.t, width: iw, height: ih, "class": "fx-hit" }));
    svg.appendChild(g);

    var legend = document.createElement("div");
    legend.className = "fx-legend";
    legend.style.marginTop = "4px";
    var items = series.map(function (s) {
      return '<span><i style="background:' + s.color + '"></i>' + s.name + "</span>";
    });
    items.push('<span><i style="background:var(--fx-warn)"></i>阈值虚线</span>');
    items.push('<span><i style="background:var(--fx-fall-line)"></i>报警区间</span>');
    legend.innerHTML = items.join("");
    this.host.appendChild(legend);
    return true;
  };

  ProbChart.prototype.setCursor = function (t) {
    if (!this.cursor || !this.geom) return;
    var x = this.geom.x(Math.min(t, this.data.times[this.data.times.length - 1]));
    this.cursor.setAttribute("x1", x);
    this.cursor.setAttribute("x2", x);
  };

  /* ======================================================== 工具 */
  function nearestFrame(frames, t) {
    if (!frames.length) return null;
    var lo = 0, hi = frames.length - 1, ans = frames[0];
    while (lo <= hi) {
      var m = (lo + hi) >> 1;
      if (frames[m].t <= t + 1e-6) { ans = frames[m]; lo = m + 1; } else { hi = m - 1; }
    }
    return ans;
  }

  function idxAt(times, t) {
    if (!times || !times.length) return -1;
    var lo = 0, hi = times.length - 1, ans = 0;
    while (lo <= hi) {
      var m = (lo + hi) >> 1;
      if (times[m] <= t + 1e-6) { ans = m; lo = m + 1; } else { hi = m - 1; }
    }
    return ans;
  }

  function fmtVal(v, digits) {
    if (v === null || v === undefined || !isFinite(v)) return "—";
    return Number(v).toFixed(digits);
  }

  function fmtTick(v, ymax) {
    if (ymax >= 10) return v.toFixed(0);
    if (ymax <= 1.05) return v.toFixed(2);   // 0~1 归一化量（髋高、概率）给两位，避免 0.75 显示成 0.8
    return v.toFixed(1);
  }

  function closestPeak(chartBox) {
    var head = chartBox.querySelector(".fx-chart-head");
    return head ? head.querySelector(".fx-chart-peak") : null;
  }

  /* ======================================================== 对外接口 */
  var metricCharts = [];
  var probChart = null;

  FX.charts = {
    init: function () {
      metricCharts = FX.$$("#charts .fx-chart-plot").map(function (h) { return new MetricChart(h); });
      var probHost = FX.$("dlcurvebox");
      if (probHost) probChart = new ProbChart(probHost);
      var timer = null;
      global.addEventListener("resize", function () {
        clearTimeout(timer);
        timer = setTimeout(function () { FX.charts.renderAll(); }, 160);
      });
    },

    hasData: function () {
      var s = FX.state;
      return !!(s.frames && s.frames.length);
    },

    renderAll: function () {
      var s = FX.state;
      if (!metricCharts.length) return;
      if (!s.frames || !s.frames.length) {
        metricCharts.forEach(function (c) {
          c.host.innerHTML = '<div class="fx-empty" style="padding:18px 0">选择视频后显示逐帧曲线</div>';
          var p = closestPeak(c.chartBox);
          if (p) p.textContent = "—";
        });
        FX.charts.renderProb();
        return;
      }
      metricCharts.forEach(function (c) { c.render(s.frames, s.dur, (s.data && s.data.events) || []); });
      FX.charts.renderProb();
      FX.charts.setCursor(FX.$("v") ? FX.$("v").currentTime || 0 : 0);
    },

    renderProb: function () {
      if (!probChart) return;
      var s = FX.state;
      var host = probChart.host;
      if (s.MODE === "rule") {
        host.innerHTML = '<div class="fx-empty" style="padding:18px">规则系统为确定性判定，不输出概率分布；' +
          "切换到 MLP 或 TCN 查看模型的三分类概率。</div>";
        return;
      }
      var dl = s.data && s.data.dl ? s.data.dl[s.MODE] : null;
      if (!dl) {
        host.innerHTML = '<div class="fx-empty" style="padding:18px">该视频尚未运行 ' +
          s.MODE.toUpperCase() + " 推理，可在「检测算法」卡片中点击「立即推理」。</div>";
        return;
      }
      if (dl.error) {
        host.innerHTML = '<div class="fx-empty" style="padding:18px">推理失败：' + FX.esc(dl.error) + "</div>";
        return;
      }
      var ok = probChart.render(dl, s.dur);
      if (!ok) host.innerHTML = '<div class="fx-empty" style="padding:18px">该视频没有可用的模型输出</div>';
    },

    setCursor: function (t) {
      metricCharts.forEach(function (c) { c.setCursor(t); });
      if (probChart) probChart.setCursor(t);
    },

    clear: function () {
      metricCharts.forEach(function (c) {
        c.host.innerHTML = '<div class="fx-empty" style="padding:18px 0">选择视频后显示逐帧曲线</div>';
        c.geom = null;
        c.cursor = null;
        c.dot = null;
      });
      if (probChart) probChart.host.innerHTML = '<div class="fx-empty" style="padding:18px">切换到 MLP 或 TCN 后显示</div>';
    }
  };
})(window);
