// ============================================================================
// 浏览器真实交互回归（CDP 驱动无头 Edge/Chrome）
//
//   node tests/cdp_interactions.js
//   环境变量：FD_BASE（页面基址） FD_CDP（调试端口） FD_REPORT（报告路径）
//
// 八组（只锁功能与状态可辨，不锁类名 / 布局 / 色值 / 组件形态）：
//   1. 数据集页交互   —— 分页 / 视频筛选 / 类别筛选
//   2. 检测页基础交互 —— 深链接 / 播放控制 / 事件跳转 / 时间轴跳转
//   3. 推理闭环       —— 选视频 → 切 MLP/TCN → 立即推理 → 校验概率/曲线/事件/后端一致
//   4. 结果一致性     —— 切回规则后概率区清空，旧结果不残留
//   5. 重复提交与切换 —— 忙碌态 / 连点防重 / 快速切换一致性
//   6. 短视频边界     —— 0.4s 短于窗口不产生窗口并给出明确提示
//   7. 权重缺失降级   —— 模拟 /api/models 缺失时禁用按钮并回落规则系统
//   8. 控件交互状态   —— 主次区分 / hover / focus-visible / 选中态 / 禁用态可辨
//
// 原则：
//   - 开心路径全部用真实权重 + 真实视频，概率来自 /api/infer 的真实前向；
//   - 只有「后端不可用」类场景（权重缺失）用 Fetch 域模拟响应，
//     用例名里写明「模拟」，绝不把模拟值当成模型输出。
// ============================================================================
const fs = require("fs");
const path = require("path");
const os = require("os");
const { execFileSync } = require("child_process");

const BASE = process.env.FD_BASE || "http://127.0.0.1:8765/demo.html";
const CDP = process.env.FD_CDP || "http://127.0.0.1:9333";
const REPORT = process.env.FD_REPORT ||
  path.join(__dirname, "..", "output", "test_report.d", "cdp.json");
const ROOT_URL = BASE.replace(/\/demo\.html.*$/, "");

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function main() {
  const list = await (await fetch(CDP + "/json/list")).json();
  const page = list.find((t) => t.type === "page");
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0;
  const pending = new Map();
  let onLoad = null;
  const net = { reqs: [], jobs: [], jobReqs: [] };
  const errors = [];
  let fetchHandler = null;

  ws.addEventListener("message", (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.method === "Page.loadEventFired" && onLoad) { onLoad(); onLoad = null; }
    if (msg.method === "Runtime.exceptionThrown") {
      const d = msg.params.exceptionDetails || {};
      errors.push((d.exception && d.exception.description) || d.text || "unknown");
    }
    if (msg.method === "Network.requestWillBeSent") {
      const r = msg.params.request || {};
      if (r.url && r.url.indexOf("/api/") >= 0) {
        net.reqs.push({ url: r.url, method: r.method, postData: r.postData || "" });
      }
      if (r.url && r.url.indexOf("/api/job?id=") >= 0) {
        net.jobReqs.push({ requestId: msg.params.requestId, url: r.url });
      }
    }
    if (msg.method === "Network.responseReceived") {
      const r = msg.params.response || {};
      if (r.url && r.url.indexOf("/api/job?id=") >= 0) {
        net.jobs.push({ requestId: msg.params.requestId, url: r.url, status: r.status });
      }
    }
    if (msg.method === "Fetch.requestPaused" && fetchHandler) fetchHandler(msg);
    if (msg.id && pending.has(msg.id)) {
      pending.get(msg.id)(msg);
      pending.delete(msg.id);
    }
  });
  await new Promise((r) => ws.addEventListener("open", r));

  const send = (method, params) =>
    new Promise((resolve) => {
      const mid = ++id;
      pending.set(mid, resolve);
      ws.send(JSON.stringify({ id: mid, method, params: params || {} }));
    });

  const evaluate = async (expr) => {
    const r = await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true });
    const res = r.result || {};
    if (res.exceptionDetails) return { __error: res.exceptionDetails.text };
    return res.result ? res.result.value : null;
  };

  const results = [];
  const check = (name, ok, detail) => {
    results.push({ name, status: ok ? "PASS" : "FAIL", detail: detail || "", critical: true });
    console.log((ok ? "  PASS  " : "  FAIL  ") + name + (detail ? "（" + detail + "）" : ""));
  };
  const skip = (name, reason) => {
    results.push({ name, status: "SKIP", detail: reason, critical: true });
    console.log("  SKIP  " + name + "（" + reason + "）");
  };
  const section = (t) => console.log("\n== " + t + " ==");

  let navSeq = 0;
  // 只改 hash 属同文档导航：不重载，状态会残留；所以加查询参数强制重载
  const goto = async (hash, marker, timeout) => {
    const url = BASE + "?n=" + (++navSeq) + hash;
    const key = hash.replace("#", "").split(",")[0];
    const limit = timeout || 25000;
    const loaded = new Promise((res) => { onLoad = res; setTimeout(res, Math.min(limit, 15000)); });
    await send("Page.navigate", { url });
    await loaded;
    const t0 = Date.now();
    while (Date.now() - t0 < limit) {
      const st = await evaluate("(() => ({ hash: location.hash, ok: !!((" + marker + ")()) }))()");
      if (st && String(st.hash).indexOf(key) >= 0 && st.ok) return true;
      await sleep(250);
    }
    return false;
  };

  const waitExpr = async (expr, timeout) => {
    const t0 = Date.now();
    const limit = timeout || 30000;
    while (Date.now() - t0 < limit) {
      const v = await evaluate("(() => { try { return (" + expr + "); } catch (e) { return false; } })()");
      if (v) return v;
      await sleep(300);
    }
    return null;
  };
  const num = (expr) =>
    evaluate("(() => { try { return (" + expr + "); } catch (e) { return null; } })()");

  await send("Page.enable");
  await send("Runtime.enable");
  await send("Network.enable");

  /* ==================================================================
     1. 页面基础交互
     ================================================================== */
  section("1. 数据集页（前端分页 / 筛选）");
  const dsReady = await goto("#dataset",
    "() => { var pg = document.getElementById('pg-dataset'); return !!pg && !pg.hidden && getComputedStyle(pg).display !== 'none' && document.querySelectorAll('#frTable tr').length > 0 && /共 \\d+ 行/.test(document.getElementById('frPager').textContent); }");
  check("数据集页加载完成", dsReady === true, dsReady ? "" : "等待超时");

  const rowInfo = await evaluate(`(() => {
    const info = document.getElementById("frPager").textContent.replace(/\\s+/g, " ").trim();
    const cell = document.querySelector('#frTable tr [data-field="frame_idx"]') || document.querySelector("#frTable tr td:nth-child(3)");
    const first = cell ? cell.textContent : "";
    return { info, first, rows: document.querySelectorAll("#frTable tr").length };
  })()`);
  check("逐帧表首屏 50 行", rowInfo && rowInfo.rows === 50, "实际 " + (rowInfo && rowInfo.rows));
  check("分页信息显示总行数", /共 1841 行/.test(rowInfo.info), rowInfo.info.slice(0, 40));

  const p2 = await evaluate(`(() => {
    document.querySelector('#frPager [data-pg="next"]').click();
    const info = document.getElementById("frPager").textContent.replace(/\\s+/g, " ").trim();
    const cell = document.querySelector('#frTable tr [data-field="frame_idx"]') || document.querySelector("#frTable tr td:nth-child(3)");
    const first = cell ? cell.textContent : "";
    return { info, first };
  })()`);
  check("点击下一页翻到第 51–100 行", /第 51–100 行/.test(p2.info), p2.info.slice(0, 30));
  check("第二页数据确实换了帧号", p2.first === "50", "首个 frame_idx=" + p2.first);

  const filt = await evaluate(`(() => {
    const sel = document.getElementById("frVideo");
    sel.value = "V03";
    sel.dispatchEvent(new Event("change"));
    const rows = document.querySelectorAll("#frTable tr").length;
    const cell = document.querySelector('#frTable tr [data-field="video"]') || document.querySelector("#frTable tr td:nth-child(1)");
    const first = cell ? cell.textContent : "";
    const info = document.getElementById("frPager").textContent.replace(/\\s+/g, " ").trim();
    return { rows, first, info };
  })()`);
  check("按视频筛选逐帧表", filt.first === "V03" && filt.rows > 0,
    "行数 " + filt.rows + " · " + filt.info.slice(0, 26));

  const cls = await evaluate(`(() => {
    const s = document.getElementById("dsClass");
    s.value = "跌倒";
    s.dispatchEvent(new Event("change"));
    return new Promise(res => setTimeout(() => {
      const n = document.querySelectorAll("#dsTable tr").length;
      const cell = document.querySelector('#dsTable tr [data-field="class"]') || document.querySelector("#dsTable tr td:nth-child(3)");
      const badge = cell ? cell.textContent.trim() : "";
      res({ n, badge, count: document.getElementById("dsCount").textContent });
    }, 400));
  })()`);
  check("按类别筛选验收视频", cls.n === 5 && /跌倒/.test(cls.badge), cls.n + " 行 · " + cls.count);

  section("2. 检测页基础交互");
  const detReady = await goto("#detect,tcn,2",
    "() => { var m = document.getElementById('topModel'); var v = document.getElementById('v'); return !!m && /TCN/i.test(m.textContent) && !!v && v.readyState >= 1 && v.duration > 0.5; }");
  check("深链接切页 + TCN + 2.mp4 就绪", detReady === true, detReady ? "" : "等待超时");

  const play1 = await evaluate(`(() => {
    const v = document.getElementById("v");
    v.pause(); v.currentTime = 0;
    return { paused: v.paused, t: v.currentTime };
  })()`);
  const play2 = await evaluate(`(() => {
    document.getElementById("playPause").click();
    const v = document.getElementById("v");
    return { paused: v.paused, label: (document.getElementById("playPauseText") || document.getElementById("playPause")).textContent.trim() };
  })()`);
  check("播放按钮真的控制视频", play1.paused === true && play2.paused === false,
    "暂停→" + (play2.paused ? "暂停" : "播放") + "（按钮文字：" + play2.label + "）");

  const jump = await evaluate(`(() => {
    const v = document.getElementById("v");
    v.pause(); v.currentTime = 0;
    const before = v.currentTime;
    document.getElementById("nextEv").click();
    return { before, after: v.currentTime };
  })()`);
  check("下一事件按钮跳到报警时刻", jump.after > 0.8,
    jump.before.toFixed(2) + "s → " + jump.after.toFixed(2) + "s");

  const timeline = await evaluate(`(() => {
    const tl = document.getElementById("tl");
    const r = tl.getBoundingClientRect();
    tl.dispatchEvent(new MouseEvent("click", { clientX: r.left + r.width * 0.5, bubbles: true }));
    const v = document.getElementById("v");
    return { t: v.currentTime, dur: parseFloat(document.getElementById("dur").textContent) };
  })()`);
  check("时间轴点击跳转到中段", timeline.t > 0.5 && timeline.t < timeline.dur,
    timeline.t.toFixed(2) + "s / " + timeline.dur + "s");

  // 空格快捷键控制播放/暂停（P1-6：pg.dataset.active === "true"）
  const spacePlay = await evaluate(`(() => {
    const v = document.getElementById("v");
    if (document.activeElement && document.activeElement.blur) document.activeElement.blur();
    v.pause();
    const before = v.paused;
    document.dispatchEvent(new KeyboardEvent("keydown", { key: " ", bubbles: true, cancelable: true }));
    return new Promise((res) => setTimeout(() => res({ before, after: v.paused }), 250));
  })()`);
  check("检测页空格键可触发视频播放", spacePlay && spacePlay.before === true && spacePlay.after === false,
    spacePlay ? ("paused: " + spacePlay.before + " → " + spacePlay.after) : "未执行");

  // 跨页回归（P0-4）：访问模型中心后回检测页，S.modelStat 不应被外层对象覆写
  // /api/models 首次调用要加载权重做自检（冷启动约 3s），因此等待 modelStat 就绪再回检测页，
  // 而不是固定等 600ms——断言的是状态是否正确，不是接口有多快。
  const crossPage = await evaluate(`(() => {
    FX.go("models");
    return new Promise((res) => {
      var t0 = Date.now();
      (function waitStat() {
        var ms = FX.state.modelStat || {};
        var ready = !!(ms.mlp && typeof ms.mlp.available === "boolean"
                       && ms.tcn && typeof ms.tcn.available === "boolean");
        if (ready || Date.now() - t0 > 8000) {
          FX.go("detect");
          setTimeout(() => {
            var st = FX.state.modelStat || {};
            var mlpBtn = document.querySelector('#modesel [data-mode="mlp"]');
            res({
              hasMlp: !!(st.mlp && typeof st.mlp.available === "boolean"),
              hasTcn: !!(st.tcn && typeof st.tcn.available === "boolean"),
              mlpAvailable: !!(st.mlp && st.mlp.available),
              mlpDisabled: mlpBtn ? mlpBtn.getAttribute("aria-disabled") : "missing",
              waitedMs: Date.now() - t0
            });
          }, 350);
          return;
        }
        setTimeout(waitStat, 100);
      })();
    });
  })()`);
  check("访问模型中心后回检测页，modelStat 仍可读到各模型状态",
    crossPage && crossPage.hasMlp && crossPage.hasTcn && crossPage.mlpDisabled !== "true",
    crossPage ? JSON.stringify(crossPage) : "未执行");

  /* ==================================================================
     2. 推理闭环（真实权重、真实视频）
     ================================================================== */
  async function inferFlow(model) {
    const tag = model.toUpperCase();
    section("3. 推理闭环：" + tag);

    const ok = await goto("#detect",
      "() => document.querySelectorAll('#tabs [data-video]').length > 0 && FX.state.LIST.length > 0");
    if (!ok) { check(tag + " 检测页就绪", false, "等待超时"); return; }

    await evaluate("FX.detect.select('2')");
    const ready = await waitExpr("!!(FX.state.data && FX.state.data.name === '2')", 25000);
    check(tag + " 选中 2.mp4 并加载结果", !!ready, ready ? "" : "demo JSON 未加载");

    const st = await evaluate(`(() => {
      var b = document.querySelector('#modesel [data-mode="${model}"]');
      if (!b) return { none: true };
      b.click();
      var active = document.querySelector('#modesel [data-mode][aria-pressed="true"]');
      return { on: active ? active.dataset.mode : "",
               disabled: b.getAttribute("aria-disabled") };
    })()`);
    check(tag + " 切到 " + tag + " 模式", st.on === model && st.disabled !== "true",
      "当前模式 " + st.on + (st.disabled === "true" ? "（按钮被禁用）" : ""));

    net.reqs.length = 0;
    net.jobs.length = 0;
    net.jobReqs.length = 0;
    // 已有结果时面板给的是「重新推理」，同样走 /api/infer，所以两种情况都要真的点一次
    const btnSel = await evaluate("(() => document.getElementById('runbtn') ? 'runbtn' : (document.getElementById('runbtn2') ? 'runbtn2' : ''))()");
    const hasBtn = !!btnSel;
    let jobId = null;
    if (hasBtn) {
      await evaluate("document.getElementById('" + btnSel + "').click()");
      check(tag + " 点击「" + (btnSel === "runbtn" ? "立即推理" : "重新推理") + "」", true);
      jobId = await waitExpr("(() => FX.state.activeJob || '')()", 20000);
    } else {
      check(tag + " 推理入口存在", false, "既无结果也无推理按钮");
    }

    // 先在面板上等「任务完成」，再等页面概率更新。
    // 顺序不能反：页面里可能还留着上一次的结果，直接等概率会立刻通过，
    // 造成「拿旧结果当新结果」的假通过。
    let jobState = null;
    if (jobId) {
      for (let i = 0; i < 400; i++) {
        const js = await evaluate("(async () => { try { const r = await fetch('api/job?id=" +
          jobId + "'); return await r.json(); } catch (e) { return null; } })()");
        if (js && (js.state === "done" || js.state === "error")) {
          jobState = js.state;
          break;
        }
        await sleep(500);
      }
    }
    check(tag + " 任务进入队列并完成", jobState === "done",
      "state=" + String(jobState) + (jobState === "error" ? "（推理失败）" : ""));

    // 页面每 900ms 轮询一次，完成后还要 loadList + select 重载结果，给它一拍
    await sleep(1600);

    const done = await waitExpr(
      "!!(FX.state.data && FX.state.data.dl && FX.state.data.dl['" + model + "'] && " +
      "(FX.state.data.dl['" + model + "'].probs || []).length > 0)", 150000);
    check(tag + " 页面拿到真实推理结果", !!done, done ? "" : "150s 内未出现概率");

    const inferReqs = net.reqs.filter((r) => r.url.indexOf("/api/infer") >= 0);
    check(tag + " 请求确实提交到 /api/infer", inferReqs.length > 0,
      inferReqs.length ? (inferReqs.length + " 次：" + inferReqs.map((r) => r.postData).join(" | "))
        : "本轮未捕获到 /api/infer 请求");
    if (inferReqs.length) {
      check(tag + " 请求体 model 与模式一致",
        inferReqs[0].postData.indexOf('"' + model + '"') >= 0, inferReqs[0].postData);
    }

    const probs = await num("(FX.state.data.dl['" + model + "'].probs || [])");
    check(tag + " 三分类概率非空", Array.isArray(probs) && probs.length > 0,
      Array.isArray(probs) ? probs.length + " 窗 × " + (probs[0] || []).length + " 类" : "无概率");

    if (Array.isArray(probs) && probs.length) {
      const badLen = probs.filter((p) => p.length !== 3).length;
      const sums = probs.map((p) => p.reduce((a, b) => a + b, 0));
      const badSum = sums.filter((s) => Math.abs(s - 1) > 1e-3).length;
      check(tag + " 每窗 3 类概率", badLen === 0, "异常窗口 " + badLen);
      check(tag + " 概率和为 1", badSum === 0,
        "区间 " + Math.min.apply(null, sums).toFixed(6) + " ~ " + Math.max.apply(null, sums).toFixed(6));
    }

    const chart = await evaluate(`(() => {
      var box = document.getElementById("dlcurvebox");
      if (!box) return { none: true };
      var series = box.querySelectorAll("[data-series]");
      if (series.length) {
        var pts = parseInt(series[0].getAttribute("data-points") || "0", 10);
        if (!pts) {
          var d0 = series[0].getAttribute("d") || "";
          pts = (d0.match(/L/g) || []).length;
        }
        return { paths: series.length, points: pts };
      }
      var svg = box.querySelector("svg");
      if (!svg) return { none: true };
      var paths = svg.querySelectorAll("path[d]");
      var d = paths.length ? (paths[0].getAttribute("d") || "") : "";
      return { paths: paths.length, points: (d.match(/L/g) || []).length };
    })()`);
    check(tag + " 概率曲线有真实数据", chart && chart.paths === 3 && chart.points > 2,
      chart && !chart.none ? (chart.paths + " 条曲线 / " + chart.points + " 个数据点") : "未渲染");

    const pageEvents = await num("(FX.state.data.dl['" + model + "'].events || [])");
    const shown = await num("(() => { var el = document.getElementById('mtime'); if (el && el.dataset && el.dataset.eventCount !== undefined) return +el.dataset.eventCount; var t = el ? el.textContent : ''; var m = /事件 (\\d+)/.exec(t); return m ? +m[1] : -1; })()");
    check(tag + " 页面事件数与结果一致", Array.isArray(pageEvents) && shown === pageEvents.length,
      "页面 " + shown + " 次 / 数据 " + (pageEvents ? pageEvents.length : "?") + " 次");

    // 用页面同源请求拿任务结果比对（后端真实数据；node 侧直连在本机偶发取不到）
    if (jobId) {
      const js = await evaluate("(async () => { try { const r = await fetch('api/job?id=" +
        jobId + "'); return await r.json(); } catch (e) { return null; } })()");
      if (js && js.meta) {
        const be = (((js.meta || {}).dl || {})[model] || {}).events || [];
        const beProbs = (((js.meta || {}).dl || {})[model] || {}).probs || [];
        check(tag + " 与后端任务结果一致", be.length === (pageEvents || []).length,
          "任务 " + jobId + " 后端 " + be.length + " 次 / 页面 " + (pageEvents || []).length + " 次");
        check(tag + " 页面概率与后端逐窗一致",
          beProbs.length === (probs || []).length &&
          (!beProbs.length || Math.abs(beProbs[0][1] - probs[0][1]) < 1e-6),
          "后端 " + beProbs.length + " 窗 / 页面 " + ((probs || []).length) + " 窗");
      } else {
        skip(tag + " 与后端任务结果比对", "任务 " + jobId + " 查不到结果：" +
          JSON.stringify(js).slice(0, 100));
      }
    } else {
      skip(tag + " 与后端任务结果比对", "未捕获到任务号（页面复用了已有结果）");
    }
  }

  await inferFlow("mlp");
  await inferFlow("tcn");

  /* ==================================================================
     3. 结果一致性
     ================================================================== */
  section("4. 切回规则系统后的状态清理");
  const back = await evaluate(`(() => {
    document.querySelector('#modesel [data-mode="rule"]').click();
    return new Promise(res => setTimeout(() => {
      const txt = (id) => (document.getElementById(id) || {}).textContent || "";
      const active = document.querySelector('#modesel [data-mode][aria-pressed="true"]');
      res({
        mode: active ? active.dataset.mode : "",
        pn: txt("pnv"), pl: txt("plv"), pf: txt("pfv"),
        st: txt("st"), src: txt("stSource"),
        badge: (document.getElementById("badge") || {}).textContent || ""
      });
    }, 500));
  })()`);
  check("切回规则后概率区清空", back.pn === "—" && back.pl === "—" && back.pf === "—",
    "pn/pl/pf = " + [back.pn, back.pl, back.pf].join(" / "));
  check("切回规则后大字状态不再显示模型结论", back.src.indexOf("规则系统") >= 0,
    "来源：" + back.src + " · 状态：" + back.st);
  check("切回规则后报警徽标不残留",
    back.badge.indexOf("MLP") < 0 && back.badge.indexOf("TCN") < 0, back.badge || "（空）");

  /* ==================================================================
     4. 异常与边界
     ================================================================== */
  section("5. 重复提交与快速切换");
  await goto("#detect", "() => document.querySelectorAll('#modesel [data-mode]').length === 3");
  await evaluate("FX.detect.select('2')");
  await waitExpr("!!(FX.state.data && FX.state.data.name === '2')", 20000);
  await evaluate(`document.querySelector('#modesel [data-mode="mlp"]').click()`);
  const entrySel = await evaluate("(() => document.getElementById('runbtn') ? 'runbtn' : (document.getElementById('runbtn2') ? 'runbtn2' : ''))()");
  const hasRunBtn = !!entrySel;

  if (hasRunBtn) {
    net.reqs.length = 0;
    await evaluate("(() => { var b = document.getElementById('" + entrySel + "'); b.click(); b.click(); b.click(); return true; })()");
    // 忙碌态只在推理进行中存在（本机约 1.5s），必须点完立刻读，睡 3s 再读必然已经结束
    const busyNow = await evaluate(`(() => ({
      inf: FX.state.inferring,
      busy: !!document.querySelector('#runbtn[aria-busy="true"], #runbtn2[aria-busy="true"], #runbtn[disabled], #runbtn2[disabled]')
    }))()`);
    check("推理中按钮进入忙碌态", busyNow && (busyNow.inf === "mlp" || busyNow.busy),
      "inferring=" + String(busyNow && busyNow.inf) + " busy=" + String(busyNow && busyNow.busy));
    await sleep(3000);
    const n = net.reqs.filter((r) => r.url.indexOf("/api/infer") >= 0).length;
    check("连点三次只提交一次推理请求", n === 1, "实际 " + n + " 次 /api/infer");
    await waitExpr("(() => FX.state.inferring === null)()", 150000);
  } else {
    skip("重复提交防护", "页面没有推理入口（既无结果也无按钮）");
  }

  const fast = await evaluate(`(() => {
    var q = (m) => document.querySelector('#modesel [data-mode="' + m + '"]');
    q("tcn").click(); q("mlp").click(); q("rule").click();
    return new Promise(res => setTimeout(() => {
      var txt = (id) => (document.getElementById(id) || {}).textContent || "";
      var active = document.querySelector('#modesel [data-mode][aria-pressed="true"]');
      res({ mode: active ? active.dataset.mode : "",
            st: txt("st"), pn: txt("pnv") });
    }, 700));
  })()`);
  check("快速切换模型后状态与本模式一致", fast.mode === "rule" && fast.pn === "—",
    "mode=" + fast.mode + " · pn=" + fast.pn + " · st=" + fast.st);

  section("6. 片段短于一个推理窗口（真实上传 0.4s 视频）");
  let shortName = null, shortErr = null;
  try {
    const tmp = path.join(os.tmpdir(), "fd_short_" + Date.now() + ".mp4");
    execFileSync("ffmpeg", ["-y", "-f", "lavfi", "-i", "color=c=gray:s=320x240:d=0.4:r=25",
      "-pix_fmt", "yuv420p", tmp], { stdio: "ignore" });
    const buf = fs.readFileSync(tmp);
    const r = await fetch(ROOT_URL + "/api/upload", {
      method: "POST", headers: { "X-Filename": encodeURIComponent("_short04.mp4") }, body: buf,
    });
    const j = await r.json();
    if (j.ok) {
      shortName = j.name;
      for (let i = 0; i < 60; i++) {
        await sleep(500);
        const s = await (await fetch(ROOT_URL + "/api/job?id=" + j.job)).json();
        if (s.state === "done" || s.state === "error") break;
      }
    } else {
      shortErr = "上传被拒：" + (j.error || "unknown");
    }
    fs.unlinkSync(tmp);
  } catch (e) {
    shortName = null;
    shortErr = String((e && e.message) || e).slice(0, 120);
  }

  if (!shortName) {
    skip("片段过短的提示", "本机无法生成/上传测试片段：" + (shortErr || "未知原因"));
  } else {
    await waitExpr("(() => { FX.detect.select('" + shortName + "'); return true; })()", 8000);
    const loaded = await waitExpr("!!(FX.state.data && FX.state.data.name === '" + shortName + "')", 20000);
    if (!loaded) {
      check("片段过短：选中测试片段", false, "加载失败");
    } else {
      await evaluate(`document.querySelector('#modesel [data-mode="mlp"]').click()`);
      const hasRun = await evaluate("!!document.getElementById('runbtn')");
      if (hasRun) {
        await evaluate("document.getElementById('runbtn').click()");
        await waitExpr("(() => { var d = (FX.state.data.dl || {}).mlp; return !!(d && (d.n_windows === 0 || d.probs)); })()", 120000);
      }
      const st = await evaluate(`(() => {
        var d = ((FX.state.data || {}).dl || {}).mlp || {};
        return { n: d.n_windows, note: d.note || "", box: document.getElementById("modestate").textContent };
      })()`);
      check("片长短于窗口时不产生窗口", st.n === 0, "n_windows=" + st.n);
      check("页面明确提示无法推理", /短于|不足|无法推理/.test(st.box + st.note),
        (st.note || st.box || "").slice(0, 60));
    }
    await fetch(ROOT_URL + "/api/delete", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: shortName }),
    }).catch(() => {});
  }

  section("6b. 上传分析进度条 + 素材库叉号删除（真实 UI 流程）");
  await evaluate(`(() => {
    window.__progSamples = [];
    window.__progDone = false;
    // 上一节推理结束后 #pstage 文本仍是「识别完成」，先清空，避免把旧文本当成本次上传完成
    var st0 = document.getElementById("pstage");
    if (st0) st0.textContent = "";
    window.__progTimer = setInterval(function () {
      var el = document.getElementById("prog");
      var stage = (document.getElementById("pstage") || {}).textContent || "";
      if (stage === "识别完成") window.__progDone = true;
      window.__progSamples.push({
        on: !!(el && el.classList.contains("on")),
        stage: stage,
        pct: (document.getElementById("ppct") || {}).textContent || ""
      });
    }, 120);
    fetch("videos/2.mp4").then(function (r) { return r.blob(); }).then(function (blob) {
      FX.detect.upload(new File([blob], "_uiprog.mp4", { type: "video/mp4" }));
    });
    return true;
  })()`);
  const progDone = await waitExpr("window.__progDone === true", 90000);
  const progInfo = await evaluate(`(() => {
    clearInterval(window.__progTimer);
    var s = window.__progSamples || [];
    var stages = [], pcts = [];
    s.forEach(function (x) {
      if (x.on && stages.indexOf(x.stage) < 0) stages.push(x.stage);
      if (/分析中/.test(x.stage) && pcts.indexOf(x.pct) < 0) pcts.push(x.pct);
    });
    return { n: s.length, stages: stages, pcts: pcts, last: s.length ? s[s.length - 1] : null };
  })()`);
  check("上传后进入分析阶段并显示进度", !!progDone && progInfo.stages.some(function (x) { return /分析中/.test(x); }),
    "阶段：" + (progInfo.stages || []).join(" → ").slice(0, 80));
  check("分析进度随任务推进（至少 2 个不同百分比）", (progInfo.pcts || []).length >= 2,
    (progInfo.pcts || []).join(" "));
  check("分析完成显示 100%", !!(progInfo.last && progInfo.last.pct === "100%"),
    progInfo.last ? progInfo.last.stage : "");
  await waitExpr("(() => { return Array.from(document.querySelectorAll('#tabs .fx-videoitem')).some(function (b) { return b.dataset.id === 'uiprog'; }); })()", 15000);
  const delFlow = await evaluate(`(async () => {
    var item = document.querySelector('#tabs .fx-videoitem[data-id="uiprog"]');
    if (!item) return { ok: false, why: "未找到条目" };
    var del = item.querySelector('[data-del]');
    if (!del) return { ok: false, why: "无叉号" };
    del.click();
    await new Promise(function (r) { setTimeout(r, 250); });
    var mask = document.querySelector('.fx-modal-mask');
    if (!mask) return { ok: false, why: "未弹出页内确认框" };
    var title = (mask.querySelector('.fx-modal-title') || {}).textContent || "";
    mask.querySelector('[data-act="ok"]').click();
    for (var i = 0; i < 40; i++) {
      await new Promise(function (r) { setTimeout(r, 250); });
      if (!document.querySelector('#tabs .fx-videoitem[data-id="uiprog"]')) return { ok: true, title: title };
    }
    return { ok: false, why: "确认后条目仍在列表", title: title };
  })()`);
  check("叉号弹出页内确认框并移除条目", !!(delFlow && delFlow.ok), delFlow ? (delFlow.why || delFlow.title) : "无返回");
  const libAfter = await (await fetch(ROOT_URL + "/api/videos")).json();
  check("移除后素材列表与后端一致", !(libAfter.videos || []).some(function (v) { return v.id === "uiprog"; }),
    "共 " + ((libAfter.videos || []).length) + " 段");

  section("7. 权重缺失时的降级表现（模拟 /api/models，不涉及推理数值）");
  await send("Fetch.enable", { patterns: [{ urlPattern: "*/api/models*", requestStage: "Request" }] });
  fetchHandler = async (msg) => {
    const body = JSON.stringify({
      models: {
        mlp: { name: "mlp", available: false, state: "missing", reason: "（模拟）权重目录不存在", folds: [] },
        tcn: { name: "tcn", available: false, state: "missing", reason: "（模拟）权重目录不存在", folds: [] },
        stgcn: { name: "stgcn", available: false, state: "missing", reason: "（模拟）未部署", folds: [] },
      },
      modes: ["rule", "mlp", "tcn"], default: "rule",
    });
    await send("Fetch.fulfillRequest", {
      requestId: msg.params.requestId, responseCode: 200,
      responseHeaders: [{ name: "Content-Type", value: "application/json" }],
      body: Buffer.from(body, "utf-8").toString("base64"),
    });
  };

  await goto("#detect,mlp,2", "() => document.querySelectorAll('#modesel [data-mode]').length === 3");
  const degraded = await waitExpr(`(() => {
    var b = document.querySelector('#modesel [data-mode="mlp"]');
    if (!b || b.getAttribute("aria-disabled") !== "true") return false;
    var active = document.querySelector('#modesel [data-mode][aria-pressed="true"]');
    return {
      mlp: b.getAttribute("aria-disabled"),
      tcn: document.querySelector('#modesel [data-mode="tcn"]').getAttribute("aria-disabled"),
      mode: active ? active.dataset.mode : "",
      top: document.getElementById("topModel").textContent
    };
  })()`, 20000);
  check("权重缺失时模式按钮被禁用", degraded && degraded.mlp === "true" && degraded.tcn === "true",
    degraded ? "mlp/tcn aria-disabled=true" : "按钮未禁用");
  check("深链接指向缺失模型时回落到规则系统", degraded && degraded.mode === "rule",
    degraded ? ("当前模式 " + degraded.mode + " · 顶栏 " + degraded.top) : "未回落");

  await send("Fetch.disable");
  fetchHandler = null;
  await goto("#detect", "() => !!document.getElementById('modesel')");

  /* ==================================================================
     8. 控件交互状态（hover / focus / 选中 / 禁用）
     强制伪类后读计算样式，只锁「状态可辨」，不锁形态 / 色值 / 类名
     ================================================================== */
  section("8. 控件交互状态（只锁状态可辨，不锁形态 / 色值 / 类名）");
  await send("Page.bringToFront");
  await send("DOM.enable");
  await send("CSS.enable");
  const styleOf = (sel) => waitExpr(`(() => {
    var e = document.querySelector(${JSON.stringify(sel)});
    if (!e) return null;
    var s = getComputedStyle(e);
    return { h: s.height, bg: s.backgroundColor, color: s.color,
             border: s.borderTopColor + " " + s.borderBottomColor + " " + s.borderBottomWidth,
             shadow: s.boxShadow, filter: s.filter, opacity: s.opacity, transform: s.transform,
             outline: s.outlineStyle + " " + s.outlineWidth + " " + s.outlineColor,
             cursor: s.cursor, weight: s.fontWeight };
  })()`, 8000);
  const nodeOf = async (sel) => {
    const doc = await send("DOM.getDocument", { depth: 1 });
    const rootId = doc && doc.result && doc.result.root ? doc.result.root.nodeId : null;
    if (!rootId) return null;
    const q = await send("DOM.querySelector", { nodeId: rootId, selector: sel });
    return q && q.result ? q.result.nodeId : null;
  };
  const forceState = async (sel, states) => {
    const n = await nodeOf(sel);
    if (n) await send("CSS.forcePseudoState", { nodeId: n, forcedPseudoClasses: states });
    if (states.indexOf("hover") >= 0) {
      const box = await evaluate(`(() => {
        var e = document.querySelector(${JSON.stringify(sel)});
        if (!e) return null;
        var r = e.getBoundingClientRect();
        return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
      })()`);
      if (box && box.x > 0 && box.y > 0) {
        await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: box.x, y: box.y });
      }
    } else if (states.length === 0) {
      await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: 1, y: 1 });
    }
    await sleep(450);   // 过渡时长由设计自由决定，等它走完再读
  };
  const diffKeys = (a, b) => ["bg", "color", "border", "shadow", "filter", "opacity", "transform", "outline", "weight"]
    .filter((k) => a[k] !== b[k]);

  // 主次按钮区分（含 border，允许实心 vs 线框方案）
  const upS = (await styleOf("#upbtn")) || {};
  const scanS = (await styleOf("#scanbtn")) || {};
  const priVsSec = upS.bg && scanS.bg ? diffKeys(upS, scanS) : [];
  check("主按钮与次级按钮在常态下可区分",
    priVsSec.length > 0, priVsSec.length ? ("差异项：" + priVsSec.join(",")) : "未取到样式或无差异");

  await forceState("#scanbtn", ["hover"]);
  const scanHover = (await styleOf("#scanbtn")) || {};
  const hovDiff = scanS.bg ? diffKeys(scanS, scanHover) : [];
  check("次级按钮 hover 有可观测反馈（底色/描边/阴影/文字/透明度/位移任意一项变化）",
    hovDiff.length > 0, hovDiff.length ? ("变化项：" + hovDiff.join(",")) :
      ("无变化 · before=" + JSON.stringify(scanS) + " after=" + JSON.stringify(scanHover)));
  await forceState("#scanbtn", []);

  // focus-visible 允许 outline 或 box-shadow / border 焦点环
  await forceState("#upbtn", ["focus", "focus-visible"]);
  const upFocus = (await styleOf("#upbtn")) || {};
  const focusDiff = upS.bg ? ["outline", "shadow", "border"].filter((k) => upS[k] !== upFocus[k]) : [];
  check("按钮 focus-visible 有可见焦点指示（outline/shadow/border 任一变化）",
    focusDiff.length > 0, focusDiff.length ? ("变化项：" + focusDiff.join(",")) : "无变化");
  await forceState("#upbtn", []);

  // 模式切换器：比对选中项 vs 未选中项，不再锁死“底板 + 浮块”形态
  const segOn = (await styleOf('#modesel [data-mode][aria-pressed="true"]')) || {};
  const segOff = (await styleOf('#modesel [data-mode]:not([aria-pressed="true"])')) || {};
  const segDiff = segOn.bg && segOff.bg ? diffKeys(segOn, segOff) : [];
  check("模式切换器选中项与未选中项可区分",
    segDiff.length > 0, segDiff.length ? ("差异项：" + segDiff.join(",")) : "无差异");

  const chipS = (await styleOf("#topState")) || {};
  check("状态 Chip 不可点（cursor 非 pointer）",
    !!chipS.cursor && chipS.cursor !== "pointer", chipS.cursor ? "cursor=" + chipS.cursor : "未取到样式");

  await goto("#dataset", "() => !!document.getElementById('dsSearch')");
  const pagerIdx = await waitExpr(`(() => {
    var e = document.querySelector('#frPager [data-pg="current"], #frPager [aria-current="page"]');
    return e ? e.textContent.trim() : null;
  })()`, 8000);
  check("分页有当前页指示", !!pagerIdx, pagerIdx ? String(pagerIdx) : "未找到当前页指示");

  /* ---- 禁用态：不响应 hover，且与可用态在视觉或光标上可区分 ---- */
  const disGhost = (await styleOf("#frPager button[disabled]")) || null;
  const enGhost = (await styleOf("#frPager button:not([disabled])")) || null;
  await forceState("#frPager button[disabled]", ["hover"]);
  const disHover = (await styleOf("#frPager button[disabled]")) || {};
  const disDiff = disGhost && disGhost.bg ? diffKeys(disGhost, disHover) : ["未取到样式"];
  check("禁用分页按钮 hover 不亮起（底色/文字/描边/阴影无变化）",
    !!disGhost && !!disGhost.bg && disDiff.length === 0,
    disGhost ? ("变化项：" + (disDiff.join(",") || "无")) : "未找到禁用按钮");
  await forceState("#frPager button[disabled]", []);
  const disVsEn = disGhost && enGhost ? ["color", "bg", "opacity", "cursor"].filter((k) => disGhost[k] !== enGhost[k]) : [];
  check("禁用与可用分页按钮在视觉或光标上可区分",
    disVsEn.length > 0, disVsEn.length ? ("差异项：" + disVsEn.join(",")) : "无差异");

  /* ==================================================================
     9. 报告
     ================================================================== */
  const totals = { PASS: 0, FAIL: 0, SKIP: 0 };
  results.forEach((r) => { totals[r.status] += 1; });
  const criticalSkips = results.filter((r) => r.status === "SKIP" && r.critical).length;
  const result = totals.FAIL ? "FAIL" : (criticalSkips ? "INCOMPLETE" : "PASS");

  console.log("\n" + "-".repeat(64));
  console.log("PASS: " + totals.PASS + " | FAIL: " + totals.FAIL + " | SKIP: " + totals.SKIP +
    "   （共 " + results.length + " 项）");
  results.filter((r) => r.status !== "PASS").forEach((r) => {
    console.log("  " + r.status + " " + r.name + "：" + (r.detail || "无说明"));
  });
  if (errors.length) console.log("  页面脚本异常 " + errors.length + " 处：" + String(errors[0]).slice(0, 160));
  console.log("RESULT: " + result);

  const payload = {
    module: "cdp",
    title: "浏览器交互",
    started: new Date().toISOString(),
    result,
    complete: result === "PASS",
    totals: Object.assign({ total: results.length }, totals),
    env: { base: BASE, node: process.version, page_errors: errors.slice(0, 5) },
    items: results,
    meta: {},
  };
  fs.mkdirSync(path.dirname(REPORT), { recursive: true });
  fs.writeFileSync(REPORT, JSON.stringify(payload, null, 2), "utf-8");
  console.log("        报告：" + REPORT);

  ws.close();
  process.exit(result === "FAIL" ? 1 : (result === "INCOMPLETE" ? 2 : 0));
}

main().catch((e) => {
  console.error("CDP 测试异常:", (e && e.stack) || e);
  process.exit(2);
});
