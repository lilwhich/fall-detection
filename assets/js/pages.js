/* ============================================================================
   pages.js · 总览 / 数据集 / 模型中心 / 实验分析 / 系统设置
   所有数字取自后端真实产物：api/videos api/jobs api/models api/acceptance
   api/experiments api/system + acceptance/frames_acceptance.csv
   ========================================================================== */
(function (global) {
  "use strict";

  var FX = global.FX, S = FX.state;

  /* ---------------------------------------------------------- 数据缓存 */
  function once(key, loader) {
    if (S[key]) return Promise.resolve(S[key]);
    return loader().then(function (d) { S[key] = d; return d; });
  }

  function acceptance() { return once("acceptance", function () { return FX.api("api/acceptance"); }); }
  function experiments() { return once("experiments", function () { return FX.api("api/experiments"); }); }
  function system() { return once("system", function () { return FX.api("api/system"); }); }

  function emptyBox(text, icon) {
    return '<div class="fx-empty"><svg class="fx-ico"><use href="#' + (icon || "i-dataset") + '"/></svg><br>' +
      FX.esc(text) + "</div>";
  }

  /* ============================================================ 系统总览 */
  async function loadOverview(force) {
    if (force) { S.acceptance = null; S.experiments = null; S.system = null; }
    try {
      var res = await Promise.all([
        FX.api("api/videos"),
        FX.api("api/jobs").catch(function () { return { jobs: [] }; }),
        acceptance(),
        experiments(),
        system()
      ]);
      var videos = res[0].videos || [], jobs = res[1].jobs || [], acc = res[2], exp = res[3], sys = res[4];
      S.LIST = videos;

      // KPI
      setText("kVideoCount", videos.length);
      var totalSec = videos.reduce(function (a, v) { return a + (v.duration || 0); }, 0);
      setText("kVideoFoot", videos.length ? "合计素材 " + totalSec.toFixed(1) + " 秒" : "视频库为空");

      // 只统计过能量门控的确认事件；形态段推断的「待核」不计入，否则与 error_analysis 口径对不上
      var confOf = function (v) {
        return v.confirmed_count === undefined || v.confirmed_count === null
          ? (v.fall_count || 0) : v.confirmed_count;
      };
      var falls = videos.reduce(function (a, v) { return a + confOf(v); }, 0);
      var pending = videos.reduce(function (a, v) {
        return a + Math.max(0, (v.fall_count || 0) - confOf(v));
      }, 0);
      var hitVideos = videos.filter(function (v) { return confOf(v) > 0; }).length;
      setText("kEvents", falls);
      setText("kEventsFoot", videos.length
        ? hitVideos + " 段视频命中 · 规则系统" + (pending ? "（另有 " + pending + " 条形态推断待核）" : "")
        : "—");

      var done = jobs.filter(function (j) {
        return j.state === "done" && j.meta && j.meta.elapsed > 0 && j.meta.frames > 0;
      });
      if (done.length) {
        var fps = done.reduce(function (a, j) { return a + j.meta.frames / j.meta.elapsed; }, 0) / done.length;
        setText("kFps", fps.toFixed(1));
        setText("kFpsFoot", "近 " + done.length + " 个作业（含骨架提取）");
      } else {
        setText("kFps", "—");
        setText("kFpsFoot", "本次运行暂无完成作业");
      }

      if (FX.detect && FX.detect.homeStats) FX.detect.homeStats();

      renderOverviewVideos(videos);
      renderOverviewJobs(jobs);
      renderOverviewEvents(videos);
      renderOverviewModels(acc);
      renderOverviewSys(sys);
      setText("ovSysTime", sys.started_at ? "服务启动于 " + sys.started_at : "—");
    } catch (e) {
      FX.toast("总览加载失败：" + e.message, "err");
    }
  }

  function setText(id, v) {
    var el = FX.$(id);
    if (el) el.textContent = v;
  }

  function renderOverviewVideos(videos) {
    var box = FX.$("ovVideos");
    if (!box) return;
    if (!videos.length) { box.innerHTML = emptyBox("视频库为空，上传后这里会出现最近处理的视频", "i-detect"); return; }
    var list = videos.slice(0, 8);
    box.innerHTML = '<div class="fx-grid fx-vidgrid">' +
      list.map(function (v) {
        var poster = v.poster ? '<img src="' + FX.esc(v.poster) + '" alt="" style="width:100%;height:96px;object-fit:cover;display:block;background:var(--fx-mon-canvas)">'
          : '<div style="width:100%;height:96px;background:var(--fx-mon-canvas);display:grid;place-items:center;color:var(--fx-mon-ink-3);font-size:var(--fx-fs-xs)">无预览图</div>';
        // 真实标签为跌倒但没报出事件时不能写「正常」，否则等于把漏检说成阴性；
        // 只由形态段推断、未过门控的事件标「待核」，不计入确认次数
        var total = v.fall_count || 0;
        var conf = (v.confirmed_count === undefined || v.confirmed_count === null)
          ? total : v.confirmed_count;
        var tag;
        if (v.truth === "fall" && total === 0) {
          tag = '<span class="fx-badge is-warn">未检出</span>';
        } else if (total <= 0) {
          tag = '<span class="fx-badge is-ok">正常</span>';
        } else if (conf >= total) {
          tag = '<span class="fx-badge is-fall">' + conf + " 次</span>";
        } else if (conf <= 0) {
          tag = '<span class="fx-badge is-suspect">' + total + " 条待核</span>";
        } else {
          tag = '<span class="fx-badge is-fall">' + conf + " 次</span>" +
            '<span class="fx-badge is-line">+' + (total - conf) + "</span>";
        }
        var truth = v.truth
          ? '<span style="font-size:9.5px;font-weight:700;padding:1px 4px;border-radius:4px;border:1px solid ' +
            (v.truth === "fall" ? "var(--fx-fall)" : "var(--fx-line-2)") + ";color:" +
            (v.truth === "fall" ? "var(--fx-fall)" : "var(--fx-ink-3)") + '">' +
            FX.esc(v.truth_label || v.truth) + "</span>"
          : "";
        return '<button class="fx-card" data-vid="' + FX.esc(v.id) + '" title="' + FX.esc(v.note || v.source || "") + '" style="padding:0;overflow:hidden;text-align:left;cursor:pointer;border-color:var(--fx-line)">' +
          poster +
          '<div style="padding:8px 10px">' +
          '<div style="font-size:12.5px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;display:flex;align-items:center;gap:5px">' +
          '<span style="overflow:hidden;text-overflow:ellipsis">' + FX.esc(v.id) + "</span>" + truth + "</div>" +
          '<div class="fx-hint" style="display:flex;justify-content:space-between;margin-top:2px">' +
          "<span>" + (v.duration ? v.duration.toFixed(2) + " s" : "—") + " · " + (v.fps || "?") + "fps</span>" +
          tag +
          "</div></div></button>";
      }).join("") + "</div>";
    FX.$$("#ovVideos [data-vid]").forEach(function (b) {
      b.addEventListener("click", function () {
        FX.go("detect");
        if (FX.detect) FX.detect.select(b.dataset.vid);
      });
    });
  }

  function renderOverviewJobs(jobs) {
    var tb = FX.$("ovJobs");
    if (!tb) return;
    if (!jobs.length) {
      tb.innerHTML = '<tr><td colspan="4" class="fx-empty">本次运行还没有处理作业</td></tr>';
      return;
    }
    var stateMap = {
      done: '<span class="fx-badge is-ok">完成</span>',
      running: '<span class="fx-badge is-brand">处理中</span>',
      queued: '<span class="fx-badge">排队</span>',
      error: '<span class="fx-badge is-fall">失败</span>'
    };
    tb.innerHTML = jobs.slice(0, 8).map(function (j) {
      var models = (j.models && j.models.length) ? j.models.join("+") : "rule";
      var elapsed = j.meta && j.meta.elapsed ? j.meta.elapsed + " s" : "—";
      return "<tr><td>" + FX.esc(j.name || "—") + '</td><td class="is-muted">' + FX.esc(models) + "</td>" +
        "<td>" + (stateMap[j.state] || FX.esc(j.state)) + '</td><td class="is-num">' + elapsed + "</td></tr>";
    }).join("");
  }

  function renderOverviewEvents(videos) {
    var box = FX.$("ovEvents");
    if (!box) return;
    var rows = [];
    videos.forEach(function (v) {
      (v.events || []).forEach(function (e) {
        rows.push({ vid: v.id, t: e.t, route: e.route, detail: e.detail || "", gate: e.gate_note || "" });
      });
    });
    if (!rows.length) { box.innerHTML = emptyBox("视频库里没有已确认的跌倒事件", "i-alert"); return; }
    rows = rows.slice(0, 8);
    box.innerHTML = '<div style="padding:10px 14px;display:flex;flex-direction:column;gap:6px">' +
      rows.map(function (r) {
        return '<button class="fx-ev" data-vid="' + FX.esc(r.vid) + '" data-t="' + r.t + '" style="width:100%;text-align:left">' +
          '<svg class="fx-ico fx-ico-sm" style="color:var(--fx-fall)"><use href="#i-alert"/></svg>' +
          '<span class="fx-ev-time">' + r.t.toFixed(2) + " s</span>" +
          '<span class="fx-badge is-line">视频 ' + FX.esc(r.vid) + "</span>" +
          '<span class="fx-hint" style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">' +
          FX.esc(r.detail) + "</span>" +
          '<span class="fx-ev-tag">' + FX.esc(r.route || "") + " 路</span></button>";
      }).join("") + "</div>";
    FX.$$("#ovEvents [data-vid]").forEach(function (b) {
      b.addEventListener("click", function () {
        FX.go("detect");
        if (FX.detect) {
          FX.detect.select(b.dataset.vid).then(function () {
            var v = FX.$("v");
            if (v) { try { v.currentTime = parseFloat(b.dataset.t) + 0.1; } catch (e) {} }
          });
        }
      });
    });
  }

  function renderOverviewModels(acc) {
    var box = FX.$("ovModels");
    if (!box) return;
    if (!acc || !acc.ready || !acc.models || !acc.models.length) {
      box.innerHTML = emptyBox("未找到验收数据产物", "i-exp");
      return;
    }
    box.innerHTML = '<div style="padding:12px 14px">' + acc.models.map(function (m) {
      var w = Math.max(2, m.macro_f1 * 100);
      return '<div style="margin-bottom:10px">' +
        '<div class="fx-row-between" style="font-size:12px;margin-bottom:4px">' +
        "<span>" + FX.esc(m.name) + ' <span class="fx-badge is-line">' + FX.esc(m.cv) + "</span></span>" +
        '<span class="fx-mono">' + m.macro_f1.toFixed(4) + "</span></div>" +
        '<div class="fx-metric-bar" style="height:6px"><i style="width:' + w + '%;background:var(--fx-brand)"></i></div>' +
        '<div class="fx-hint" style="margin-top:3px">95% CI ' + m.ci[0].toFixed(3) + "~" + m.ci[1].toFixed(3) +
        " · 跌倒召回 " + FX.pct(m.fall_recall) + " · 躺下→跌倒 " + FX.pct(m.lying_as_fall) + "</div></div>";
    }).join("") + "</div>";
  }

  function renderOverviewSys(sys) {
    var box = FX.$("ovSys");
    if (!box) return;
    var pk = (sys.packages || []).map(function (p) {
      return '<span style="white-space:nowrap">' + FX.esc(p.name) + " " + FX.esc(p.version) + "</span>";
    }).join(" · ");
    box.innerHTML = '<dl class="fx-dl">' +
      kv("运行环境", sys.python + " / " + sys.platform) +
      kv("推理设备", sys.device + "（" + sys.cpu_count + " 线程可用）") +
      kv("依赖", pk || "—", true) +
      kv("已运行", fmtUptime(sys.uptime_s)) +
      kv("视频目录", (sys.paths || []).filter(function (p) { return p.key === "videos"; }).map(function (p) { return p.path; })[0] || "—") +
      kv("权重目录", (sys.paths || []).filter(function (p) { return p.key === "weights"; }).map(function (p) { return p.path; })[0] || "—") +
      "</dl>";
  }

  function kv(k, v, isHtml) {
    return "<div><dt>" + FX.esc(k) + "</dt><dd>" + (isHtml ? v : FX.esc(v)) + "</dd></div>";
  }

  function fmtUptime(s) {
    if (s === null || s === undefined) return "—";
    s = Math.round(s);
    var h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
    if (h) return h + " 小时 " + m + " 分";
    if (m) return m + " 分 " + (s % 60) + " 秒";
    return s + " 秒";
  }

  /* ============================================================ 数据集 */
  var frState = { rows: [], head: [], page: 0, size: 50, video: "" };
  var FR_COLS = ["video_id", "seq", "frame_idx", "t_sec", "label_raw", "label_class3", "pose_ok",
    "aspect_pose", "hip_y", "torso_angle_deg", "energy", "speed_norm_ps"];

  async function loadDataset() {
    try {
      var acc = await acceptance();
      if (!acc.ready) {
        FX.$("dsTable").innerHTML = '<tr><td colspan="10" class="fx-empty">' + FX.esc(acc.hint || "验收数据未生成") + "</td></tr>";
        return;
      }
      setText("dsSub", acc.videos.length + " 段视频 · " + acc.frames_total + " 帧逐帧指标");
      var files = acc.files || {};
      if (files.xlsx) FX.$("dlXlsx").href = files.xlsx;
      if (files.frames) FX.$("dlFrames").href = files.frames;
      if (files.summary) FX.$("dlSummary").href = files.summary;

      renderDatasetTable(acc.videos || []);
      if (!frState.rows.length) await loadFramesCsv(acc);
      renderFramePage();
    } catch (e) {
      FX.toast("数据集加载失败：" + e.message, "err");
    }
  }

  function renderDatasetTable(videos) {
    var q = (FX.$("dsSearch").value || "").trim().toLowerCase();
    var cls = FX.$("dsClass").value || "";
    var rows = videos.filter(function (v) {
      if (q && (v.seq || "").toLowerCase().indexOf(q) < 0 && (v.video_id || "").toLowerCase().indexOf(q) < 0) return false;
      if (cls && (v.class || "").indexOf(cls) < 0) return false;
      return true;
    });
    setText("dsCount", "筛选后 " + rows.length + " / " + videos.length + " 段");
    var tb = FX.$("dsTable");
    if (!rows.length) { tb.innerHTML = '<tr><td colspan="10" class="fx-empty">没有匹配的视频</td></tr>'; return; }
    tb.innerHTML = rows.map(function (v) {
      var isFall = (v.class || "").indexOf("跌倒") >= 0;
      return '<tr data-row="1">' +
        '<td data-field="video">' + FX.esc(v.video_id) + "</td>" +
        '<td class="fx-nowrap" data-field="seq">' + FX.esc(v.seq) + "</td>" +
        '<td class="fx-nowrap" data-field="class">' + (isFall
          ? '<span class="fx-badge is-fall">跌倒</span>'
          : '<span class="fx-badge is-warn">日常活动</span>') +
        ((v.class || "").indexOf("主动躺下") >= 0
          ? ' <span class="fx-hint">含主动躺下</span>' : "") + "</td>" +
        '<td class="is-num">' + FX.esc(v.fold) + "</td>" +
        '<td class="is-num">' + FX.esc(v.frames) + "</td>" +
        '<td class="is-num">' + (v.duration_s ? Number(v.duration_s).toFixed(2) : "—") + "</td>" +
        '<td class="is-num">' + FX.esc(v.fps) + "</td>" +
        '<td class="is-num">' + FX.pct(v.pose_rate) + "</td>" +
        "<td>" + FX.esc(v.n_class_normal) + " / " + FX.esc(v.n_class_fall) + " / " + FX.esc(v.n_class_lying) + "</td>" +
        '<td><span class="fx-badge is-ok"><i class="fx-dot"></i>官方</span></td></tr>';
    }).join("");
  }

  function splitCsvLine(line) {
    var out = [], cur = "", q = false;
    for (var i = 0; i < line.length; i++) {
      var c = line[i];
      if (c === '"') {
        if (q && line[i + 1] === '"') { cur += '"'; i++; } else { q = !q; }
      } else if (c === "," && !q) { out.push(cur); cur = ""; }
      else cur += c;
    }
    out.push(cur);
    return out;
  }

  async function loadFramesCsv(acc) {
    try {
      var r = await fetch((acc.files && acc.files.frames) || "acceptance/frames_acceptance.csv", { cache: "no-store" });
      if (!r.ok) throw new Error("HTTP " + r.status);
      var text = await r.text();
      if (text.charCodeAt(0) === 0xfeff) text = text.slice(1);
      var lines = text.split(/\r?\n/).filter(function (l) { return l.length; });
      var head = splitCsvLine(lines[0]).map(function (h) { return h.trim(); });
      var idx = {};
      head.forEach(function (h, i) { idx[h] = i; });
      var cols = FR_COLS.filter(function (c) { return idx[c] !== undefined; });
      var rows = lines.slice(1).map(function (l) {
        var cells = splitCsvLine(l);
        var o = {};
        cols.forEach(function (c) { o[c] = cells[idx[c]]; });
        return o;
      });
      frState.head = cols;
      frState.rows = rows;

      var zh = acc.frame_cols_zh || {};
      FX.$("frHead").innerHTML = "<tr>" + cols.map(function (c) {
        return "<th>" + FX.esc(zh[c] || c) + "</th>";
      }).join("") + "</tr>";

      var sel = FX.$("frVideo");
      sel.innerHTML = '<option value="">全部视频</option>' + (acc.videos || []).map(function (v) {
        return '<option value="' + FX.esc(v.video_id) + '">' + FX.esc(v.video_id) + " · " + FX.esc(v.seq) + "</option>";
      }).join("");

      setText("frSub", "共 " + rows.length + " 行 × " + cols.length + " 列（完整 26 列见 Excel / CSV）");
    } catch (e) {
      FX.$("frTable").innerHTML = '<tr><td class="fx-empty">逐帧 CSV 读取失败：' + FX.esc(e.message) + "</td></tr>";
    }
  }

  function frFiltered() {
    return frState.video ? frState.rows.filter(function (r) { return r.video_id === frState.video; }) : frState.rows;
  }

  function renderFramePage() {
    var tb = FX.$("frTable");
    if (!tb) return;
    if (!frState.rows.length) {
      tb.innerHTML = '<tr><td class="fx-empty">没有逐帧数据</td></tr>';
      FX.$("frPager").innerHTML = "";
      return;
    }
    var rows = frFiltered();
    var size = frState.size;
    var pages = Math.max(1, Math.ceil(rows.length / size));
    if (frState.page >= pages) frState.page = pages - 1;
    if (frState.page < 0) frState.page = 0;
    var start = frState.page * size;
    var slice = rows.slice(start, start + size);

    tb.innerHTML = slice.map(function (r) {
      return '<tr data-row="1">' + frState.head.map(function (c) {
        var v = r[c];
        var fld = c === "video_id" ? "video" : c;
        if (c === "label_class3") {
          var cls = v === "跌倒" ? "is-fall" : (v === "主动躺下" ? "is-warn" : (v === "正常" ? "is-ok" : ""));
          return '<td data-field="' + FX.esc(fld) + '">' + (cls ? '<span class="fx-badge ' + cls + '">' + FX.esc(v) + "</span>" : FX.esc(v)) + "</td>";
        }
        if (c === "pose_ok") return '<td data-field="' + FX.esc(fld) + '">' + (v === "1" ? '<span class="fx-badge is-ok">是</span>' : '<span class="fx-hint">否</span>') + "</td>";
        return '<td class="is-num" data-field="' + FX.esc(fld) + '">' + FX.esc(v) + "</td>";
      }).join("") + "</tr>";
    }).join("");

    // 当前页用徽标显示，四向翻页用次级按钮；disabled 由 [disabled] 统一处理
    FX.$("frPager").innerHTML =
      '<span class="fx-pager-info" data-total="' + rows.length + '">第 ' + (start + 1) + "–" + Math.min(rows.length, start + size) +
        " 行 / 共 " + rows.length + " 行</span>" +
      '<span class="fx-spacer"></span>' +
      '<div class="fx-pager-nav">' +
      '<button class="fx-btn fx-btn-sm is-quiet" data-pg="first"' + (frState.page === 0 ? " disabled" : "") + ">首页</button>" +
      '<button class="fx-btn fx-btn-sm is-quiet" data-pg="prev"' + (frState.page === 0 ? " disabled" : "") + ">上一页</button>" +
      '<span class="fx-badge is-brand fx-pager-idx" aria-current="page">' + (frState.page + 1) + " / " + pages + "</span>" +
      '<button class="fx-btn fx-btn-sm is-quiet" data-pg="next"' + (frState.page >= pages - 1 ? " disabled" : "") + ">下一页</button>" +
      '<button class="fx-btn fx-btn-sm is-quiet" data-pg="last"' + (frState.page >= pages - 1 ? " disabled" : "") + ">末页</button>" +
      "</div>";

    FX.$$("#frPager [data-pg]").forEach(function (b) {
      b.addEventListener("click", function () {
        var k = b.dataset.pg;
        if (k === "first") frState.page = 0;
        if (k === "prev") frState.page--;
        if (k === "next") frState.page++;
        if (k === "last") frState.page = pages - 1;
        renderFramePage();
      });
    });
  }

  /* ============================================================ 模型中心 */
  var MODEL_META = {
    mlp: {
      name: "MLP",
      mark: "MLP",
      desc: "非时序基线：对窗口内 235 维特征做 mean+std 池化（470 维）后接两层全连接。参数量最小，单窗最快。",
      struct: "窗口池化（mean+std）→ FC 470→128 → GELU → Dropout 0.3 → FC 128→3"
    },
    tcn: {
      name: "TCN",
      mark: "TCN",
      desc: "因果时序卷积：dilation 1/2/4/8，只在左侧 padding，逐时刻 LayerNorm，取末帧输出。",
      struct: "4 层因果 Conv1d（k=3）→ 残差 → 末帧 FC → 3 类"
    },
    stgcn: {
      name: "ST-GCN",
      mark: "GCN",
      desc: "骨架图卷积（实验性）：邻接矩阵由 MediaPipe 官方 35 条连接生成，空间图卷积 + 时间卷积。",
      struct: "9 层 ST-GCN 块（空间图卷积 + 时间卷积）→ 全局池化 → FC"
    }
  };

  async function loadModels() {
    try {
      var res = await Promise.all([
        FX.api("api/models"),
        experiments(),
        acceptance()
      ]);
      var stat = res[0].models || {}, exp = res[1], acc = res[2];
      S.modelStat = stat;

      var recs = exp.records || [];
      function best(model) {
        var sub = recs.filter(function (r) { return r.model === model && r.cv === "nested" && (r.subset || "").indexOf("全量") >= 0; });
        if (!sub.length) sub = recs.filter(function (r) { return r.model === model && r.cv === "nested"; });
        if (!sub.length) sub = recs.filter(function (r) { return r.model === model; });
        sub.sort(function (a, b) { return (b.windows || 0) - (a.windows || 0); });
        return sub[0] || null;
      }

      var cards = ["mlp", "tcn", "stgcn"].map(function (k) {
        var meta = MODEL_META[k], r = best(k), st = stat[k];
        var badge = k === "stgcn"
          ? '<span class="fx-badge is-warn">实验性 · 未部署</span>'
          : (st && st.available
            ? '<span class="fx-badge is-ok"><i class="fx-dot"></i>权重就绪</span>'
            : '<span class="fx-badge is-fall">权重缺失</span>');
        var offlineRows = [
          ["评测集", r ? (r.subset || "—") + "（" + (r.windows || "—") + " 窗）" : "—"],
          ["离线 Macro-F1", r ? r.macro_f1.toFixed(4) + "（" + r.cv + "）" : "—"],
          ["参数量 / 维度", (r ? r.params.toLocaleString() : "—") + " / " + (st && st.expected_dim ? st.expected_dim + " 维" : "235 维")],
          ["单窗耗时", r && r.ms_per_window ? r.ms_per_window + " ms" : "—"]
        ];
        var deployRows = (k === "stgcn" || !st || !st.available)
          ? [["部署状态", k === "stgcn" ? "仅实验保留，未部署" : "未就绪（" + (st ? st.state : "missing") + "）"]]
          : [
              ["权重目录", st.dir || st.weights_set || "—"],
              ["训练样本", (st.deployed_subset || "—") + (st.trained_windows ? "（" + st.trained_windows + " 窗）" : "")],
              ["窗口 / 步长", st.config ? st.config.win + " s / " + st.config.stride + " s" : "—"],
              ["权重 OOF F1", st.deployed_macro_f1 != null ? st.deployed_macro_f1.toFixed(4) + "（" + (st.deployed_cv || "nested") + "）" : "—"]
            ];
        return '<div class="fx-card"><div class="fx-card-body fx-model-card">' +
          '<div class="fx-model-head"><div class="fx-model-mark' + (k === "stgcn" ? " is-alt" : "") + '">' +
          meta.mark + '</div><div style="min-width:0"><div class="fx-model-name">' + meta.name + "</div>" +
          '<div class="fx-model-desc">' + FX.esc(meta.desc) + "</div></div></div>" +
          "<div>" + badge + "</div>" +
          '<div class="fx-hint" style="font-weight:600;color:var(--fx-ink-2);margin-top:4px">离线全量评测</div>' +
          '<dl class="fx-kv">' + offlineRows.map(function (x) {
            return "<dt>" + x[0] + "</dt><dd>" + FX.esc(x[1]) + "</dd>";
          }).join("") + "</dl>" +
          '<div class="fx-hint" style="font-weight:600;color:var(--fx-ink-2);margin-top:6px">当前部署权重来源</div>' +
          '<dl class="fx-kv">' + deployRows.map(function (x) {
            return "<dt>" + x[0] + "</dt><dd>" + FX.esc(x[1]) + "</dd>";
          }).join("") + "</dl>" +
          (st && st.available ? '<div class="fx-hint">' + FX.esc(st.weights_set_label || "") + "</div>" : "") +
          (st && !st.available ? '<div class="fx-hint" style="color:var(--fx-warn)">' + FX.esc(st.reason) + "</div>" : "") +
          "</div></div>";
      }).join("");
      FX.$("modelCards").innerHTML = cards;

      // 对比表
      var order = ["mlp", "tcn", "stgcn"];
      var tableRows = [];
      order.forEach(function (k) {
        var sub = recs.filter(function (r) { return r.model === k; });
        sub.sort(function (a, b) { return (b.cv === "nested" ? 1 : 0) - (a.cv === "nested" ? 1 : 0) || (b.windows || 0) - (a.windows || 0); });
        if (sub.length) tableRows.push(sub[0]);
      });
      var tb = FX.$("modelTable");
      if (!tableRows.length) {
        tb.innerHTML = '<tr><td colspan="10" class="fx-empty">实验档案为空</td></tr>';
      } else {
        tb.innerHTML = tableRows.map(function (r) {
          var k = r.model, meta = MODEL_META[k] || { name: k, struct: "—" };
          var st = stat[k];
          var stateBadge = k === "stgcn"
            ? '<span class="fx-badge is-warn">实验性</span>'
            : (st && st.available ? '<span class="fx-badge is-ok">已加载</span>'
              : '<span class="fx-badge is-fall">缺失</span>');
          return "<tr><td><b>" + FX.esc(meta.name) + "</b></td>" +
            '<td class="is-muted" style="font-size:11.5px">' + FX.esc(meta.struct) + "</td>" +
            '<td class="is-num">' + (r.windows ? "235" : "—") + "</td>" +
            '<td class="is-num">' + (r.params ? r.params.toLocaleString() : "—") + "</td>" +
            '<td class="is-num">' + r.macro_f1.toFixed(4) + ' <span class="fx-badge is-line">' + FX.esc(r.cv) + "</span></td>" +
            '<td class="is-num">' + (r.ci95 && r.ci95[0] !== null ? r.ci95[0].toFixed(3) + "~" + r.ci95[1].toFixed(3) : "—") + "</td>" +
            '<td class="is-num">' + FX.pct(r.fall.recall) + "</td>" +
            '<td class="is-num">' + FX.pct(r.lying_false_fall) + "</td>" +
            '<td class="is-num">' + (r.ms_per_window ? r.ms_per_window + " ms" : "—") + "</td>" +
            "<td>" + stateBadge + "</td></tr>";
        }).join("");
      }
    } catch (e) {
      FX.toast("模型中心加载失败：" + e.message, "err");
    }
  }

  /* ============================================================ 实验分析 */
  var expSubset = "验收子集 10 段";

  async function loadExperiments() {
    try {
      var exp = await experiments();
      var recs = exp.records || [];
      setText("expMeta", "生成于 " + (exp.generated_at || "—") + " · 共 " + recs.length + " 条真实运行记录");
      renderExpBars(recs);
      renderExpCM(recs);
      renderExpEvents(recs);
      renderExpTable(recs);
    } catch (e) {
      FX.toast("实验分析加载失败：" + e.message, "err");
    }
  }

  function subsetRecords(recs) {
    var out = recs.filter(function (r) { return r.subset === expSubset; });
    return out.length ? out : recs;
  }

  function renderExpBars(recs) {
    var box = FX.$("expBars");
    if (!box) return;
    var rows = subsetRecords(recs).slice().sort(function (a, b) { return b.macro_f1 - a.macro_f1; });
    if (!rows.length) { box.innerHTML = emptyBox("该数据集还没有实验记录", "i-exp"); return; }
    var bars = rows.map(function (r) {
      var w = Math.max(1, r.macro_f1 * 100);
      var ci = r.ci95 || [null, null];
      var ciHtml = (ci[0] !== null && ci[1] !== null)
        ? '<i class="fx-barrow-ci" style="left:' + (ci[0] * 100) + "%;width:" + Math.max(0.5, (ci[1] - ci[0]) * 100) + '%"></i>'
        : "";
      return '<div class="fx-barrow">' +
        '<span class="fx-barrow-name">' + (r.model || "").toUpperCase() +
        ' <span class="fx-hint">' + r.win + "s</span></span>" +
        '<span class="fx-barrow-track"><i class="fx-barrow-fill' + (r.cv === "nested" ? "" : " is-outer") +
        '" style="width:' + w + '%"></i>' + ciHtml + "</span>" +
        '<span class="fx-barrow-val">' + r.macro_f1.toFixed(4) +
        " <small>" + r.cv + "</small></span></div>";
    }).join("");

    // 刻度参考（F1 0.5 / 0.8 / 1.0），让条形长度可读
    var scale = '<div class="fx-barrow" style="margin-top:2px">' +
      "<span></span>" +
      '<span class="fx-barrow-track" style="background:transparent;height:12px">' +
      [0.5, 0.8, 1.0].map(function (v) {
        return '<span style="position:absolute;left:' + (v * 100) + "%;top:0;transform:translateX(-50%);" +
          'font-family:var(--fx-font-mono);font-size:9.5px;color:var(--fx-ink-4)">' + v.toFixed(1) + "</span>";
      }).join("") + "</span><span></span></div>";

    box.innerHTML = bars + scale;
  }

  function renderExpCM(recs) {
    var box = FX.$("expCM");
    if (!box) return;
    var rows = subsetRecords(recs).filter(function (r) { return r.confusion; });
    var nested = rows.filter(function (r) { return r.cv === "nested"; });
    if (nested.length) rows = nested;
    if (!rows.length) { box.innerHTML = emptyBox("该数据集没有混淆矩阵记录", "i-exp"); return; }
    var names = ["正常", "跌倒", "躺下"];
    var picked = {};
    rows.forEach(function (r) { if (!picked[r.model]) picked[r.model] = r; });
    box.innerHTML = '<div style="display:flex;gap:26px;flex-wrap:wrap">' + Object.keys(picked).map(function (k) {
      var r = picked[k], m = r.confusion;
      var html = '<div><div style="font-size:12px;margin-bottom:6px"><b>' + k.toUpperCase() +
        '</b> <span class="fx-hint">' + r.cv + " · " + r.windows + " 窗</span></div>" +
        '<div class="fx-cm" style="grid-template-columns:repeat(4,auto)">' +
        '<span class="fx-cm-cell fx-cm-head"></span>' +
        names.map(function (n) { return '<span class="fx-cm-cell fx-cm-head">' + n + "</span>"; }).join("");
      m.forEach(function (row, i) {
        html += '<span class="fx-cm-cell fx-cm-head">' + names[i] + "</span>";
        row.forEach(function (v, j) {
          var cls = i === j ? " is-hit" : (v > 0 ? " is-miss" : "");
          html += '<span class="fx-cm-cell' + cls + '">' + v + "</span>";
        });
      });
      html += "</div></div>";
      return html;
    }).join("") + "</div>";
    setText("cmSub", "行=真实 · 列=预测 · 绿色=正确 · 红色=错判");
  }

  function renderExpEvents(recs) {
    var tb = FX.$("expEvents");
    if (!tb) return;
    var rows = subsetRecords(recs).filter(function (r) { return r.events && r.events.fall_sequences; });
    if (!rows.length) { tb.innerHTML = '<tr><td colspan="5" class="fx-empty">没有事件级记录</td></tr>'; return; }
    tb.innerHTML = rows.map(function (r) {
      var ev = r.events;
      var det = (ev.detected !== null && ev.detected !== undefined) ? ev.detected + "/" + ev.fall_sequences : "—";
      var fp = (ev.false_events !== null && ev.false_events !== undefined)
        ? ev.false_events + " / " + ev.adl_sequences + " 段" : "—";
      return "<tr><td><b>" + (r.model || "").toUpperCase() + '</b> <span class="fx-hint">' + r.win + "s</span></td>" +
        '<td class="is-num">' + det + "</td>" +
        '<td class="is-num">' + fp + "</td>" +
        '<td class="is-num">' + (ev.median_latency_s !== null && ev.median_latency_s !== undefined ? ev.median_latency_s.toFixed(2) + " s" : "—") + "</td>" +
        '<td><span class="fx-badge is-line">' + FX.esc(r.cv) + "</span></td></tr>";
    }).join("");
  }

  function renderExpTable(recs) {
    var tb = FX.$("expTable");
    if (!tb) return;
    if (!recs.length) { tb.innerHTML = '<tr><td colspan="10" class="fx-empty">档案为空</td></tr>'; return; }
    tb.innerHTML = recs.map(function (r) {
      return "<tr><td>" + FX.esc(r.subset) + "</td>" +
        "<td><b>" + (r.model || "").toUpperCase() + "</b></td>" +
        "<td>" + (r.cv === "nested" ? '<span class="fx-badge is-ok">nested</span>'
          : '<span class="fx-badge is-warn">outer</span>') + "</td>" +
        '<td class="is-num">' + r.windows + "</td>" +
        '<td class="is-num">' + r.win + " s</td>" +
        '<td class="is-num"><b>' + r.macro_f1.toFixed(4) + "</b></td>" +
        '<td class="is-num">' + r.fall.precision.toFixed(3) + " / " + r.fall.recall.toFixed(3) + "</td>" +
        '<td class="is-num">' + FX.pct(r.lying_false_fall) + "</td>" +
        '<td class="is-num">' + (r.params ? r.params.toLocaleString() : "—") + "</td></tr>";
    }).join("");
  }

  /* ============================================================ 系统设置 */
  async function loadSettings() {
    try {
      var sys = await system();
      var env = FX.$("sysEnv");
      if (env) {
        env.innerHTML =
          kv("Python", sys.python) +
          kv("操作系统", sys.platform) +
          kv("推理设备", sys.device) +
          kv("可用线程", String(sys.cpu_count)) +
          kv("服务进程", "PID " + sys.pid) +
          kv("启动时间", sys.started_at || "—") +
          kv("已运行", fmtUptime(sys.uptime_s)) +
          kv("服务版本", sys.server || "—");
      }

      var checks = FX.$("sysChecks");
      if (checks) {
        checks.innerHTML = (sys.checks || []).map(function (c) {
          return "<tr><td>" + FX.esc(c.name) + "</td>" +
            "<td>" + (c.ok ? '<span class="fx-badge is-ok"><i class="fx-dot"></i>正常</span>'
              : '<span class="fx-badge is-fall"><i class="fx-dot"></i>异常</span>') + "</td>" +
            '<td class="is-muted" style="font-size:11.5px">' + FX.esc(c.detail) + "</td></tr>";
        }).join("") || '<tr><td colspan="3" class="fx-empty">无检查项</td></tr>';
      }

      var paths = FX.$("sysPaths");
      if (paths) {
        paths.innerHTML = (sys.paths || []).map(function (p) {
          return "<div><dt>" + FX.esc(p.label) + " " +
            (p.exists ? '<span class="fx-badge is-ok">存在</span>' : '<span class="fx-badge is-fall">缺失</span>') +
            "</dt><dd>" + FX.esc(p.path) + "</dd></div>";
        }).join("");
      }

      var params = FX.$("sysParams");
      if (params) {
        params.innerHTML = (sys.params || []).map(function (p) {
          return "<tr><td><code>" + FX.esc(p.name) + "</code></td>" +
            '<td class="is-num">' + FX.esc(p.value) + "</td>" +
            '<td class="is-muted" style="font-size:11.5px">' + FX.esc(p.desc) + "</td></tr>";
        }).join("") || '<tr><td colspan="3" class="fx-empty">无参数</td></tr>';
      }
    } catch (e) {
      FX.toast("系统信息加载失败：" + e.message, "err");
      var env2 = FX.$("sysEnv");
      if (env2) env2.innerHTML = '<div class="fx-empty">/api/system 不可用：' + FX.esc(e.message) + "</div>";
    }
  }

  /* ============================================================ 初始化 */
  FX.pages = {
    init: function () {
      var rf = FX.$("ovRefresh");
      if (rf) rf.addEventListener("click", function () { loadOverview(true); });

      var q = FX.$("dsSearch");
      if (q) {
        var t = null;
        q.addEventListener("input", function () {
          clearTimeout(t);
          t = setTimeout(function () {
            acceptance().then(function (acc) { if (acc.ready) renderDatasetTable(acc.videos || []); });
          }, 180);
        });
      }
      var cls = FX.$("dsClass");
      if (cls) cls.addEventListener("change", function () {
        acceptance().then(function (acc) { if (acc.ready) renderDatasetTable(acc.videos || []); });
      });
      var fv = FX.$("frVideo");
      if (fv) fv.addEventListener("change", function () {
        frState.video = fv.value; frState.page = 0; renderFramePage();
      });
      var fps = FX.$("frPageSize");
      if (fps) fps.addEventListener("change", function () {
        frState.size = parseInt(fps.value, 10) || 50; frState.page = 0; renderFramePage();
      });

      FX.$$("#expTabs .fx-tab").forEach(function (b) {
        b.addEventListener("click", function () {
          FX.$$("#expTabs .fx-tab").forEach(function (x) { x.classList.remove("on"); });
          b.classList.add("on");
          expSubset = b.dataset.subset;
          experiments().then(function (exp) {
            var recs = exp.records || [];
            renderExpBars(recs); renderExpCM(recs); renderExpEvents(recs);
          });
        });
      });
    },
    loadOverview: loadOverview,
    loadDataset: loadDataset,
    loadModels: loadModels,
    loadExperiments: loadExperiments,
    loadSettings: loadSettings
  };
})(window);
