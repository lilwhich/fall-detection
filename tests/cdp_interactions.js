// 用 CDP 驱动无头 Edge，验证真实点击行为（分页 / 播放 / 事件跳转 / 筛选）
// 用法：node tests/cdp_interactions.js
//   可选环境变量：FD_BASE（页面基址，默认 http://127.0.0.1:8765/demo.html）
//                 FD_CDP （调试端口，默认 http://127.0.0.1:9333）
const BASE = process.env.FD_BASE || "http://127.0.0.1:8765/demo.html";
const CDP = process.env.FD_CDP || "http://127.0.0.1:9333";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function main() {
  const list = await (await fetch(CDP + "/json/list")).json();
  const page = list.find((t) => t.type === "page");
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0;
  const pending = new Map();
  let onLoad = null;

  ws.addEventListener("message", (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.method === "Page.loadEventFired" && onLoad) { onLoad(); onLoad = null; }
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
    const r = await send("Runtime.evaluate", {
      expression: expr,
      returnByValue: true,
      awaitPromise: true
    });
    if (r.result && r.result.exceptionDetails) return { error: r.result.exceptionDetails.text };
    return r.result && r.result.result ? r.result.result.value : null;
  };

  const results = [];
  let navSeq = 0;
  const check = (name, ok, detail) => {
    results.push({ name, ok, detail });
    console.log((ok ? "  PASS  " : "  FAIL  ") + name + (detail ? "（" + detail + "）" : ""));
  };

  // 导航后必须等新文档真正提交（load 事件）再等渲染完成。
  // 两个坑：① 固定 sleep 在冷启动时会读到上一页残留的 DOM；
  //       ② 路由会把 #detect,tcn,2 改写成 #detect，所以只能校验 hash 前缀，不能全等。
  const goto = async (hash, marker, timeout) => {
    // 只改 hash 是同文档导航：不会重载，上一轮测试留下的筛选状态会残留。
    // 加查询参数强制整页重载，同时保证 load 事件一定会触发。
    const url = BASE + "?n=" + (++navSeq) + hash;
    const key = hash.replace("#", "").split(",")[0];
    const limit = timeout || 25000;
    const loaded = new Promise((res) => {
      onLoad = res;
      setTimeout(res, Math.min(limit, 15000));
    });
    await send("Page.navigate", { url });
    await loaded;
    const t0 = Date.now();
    while (Date.now() - t0 < limit) {
      const st = await evaluate(
        "(() => ({ hash: location.hash, ok: !!((" + marker + ")()) }))()"
      );
      // 允许路由归一化：#detect,tcn,2 -> #detect
      if (st && String(st.hash).indexOf(key) >= 0 && st.ok) return true;
      await sleep(250);
    }
    return false;
  };

  await send("Page.enable");
  await send("Runtime.enable");

  // ---------- 数据集页：分页 ----------
  const dsReady = await goto("#dataset", "() => document.querySelectorAll('#frTable tr').length > 0 && /共 \\d+ 行/.test(document.getElementById('frPager').textContent) && document.getElementById('pg-dataset').classList.contains('on')");
  check("数据集页加载完成", dsReady === true, dsReady ? "" : "等待超时");
  const rowInfo = await evaluate(`(() => {
    const info = document.getElementById("frPager").textContent.replace(/\\s+/g, " ").trim();
    const first = document.querySelector("#frTable tr td:nth-child(3)").textContent;
    return { info, first, rows: document.querySelectorAll("#frTable tr").length };
  })()`);
  check("逐帧表首屏 50 行", rowInfo && rowInfo.rows === 50, "实际 " + (rowInfo && rowInfo.rows));
  check("分页信息显示总行数", /共 1841 行/.test(rowInfo.info), rowInfo.info.slice(0, 40));

  const p2 = await evaluate(`(() => {
    document.querySelector('#frPager [data-pg="next"]').click();
    const info = document.getElementById("frPager").textContent.replace(/\\s+/g, " ").trim();
    const first = document.querySelector("#frTable tr td:nth-child(3)").textContent;
    return { info, first };
  })()`);
  check("点击下一页翻到第 51–100 行", /第 51–100 行/.test(p2.info), p2.info.slice(0, 30));
  check("第二页数据确实换了帧号", p2.first === "50", "首个 frame_idx=" + p2.first);

  // ---------- 数据集页：视频筛选 ----------
  const filt = await evaluate(`(() => {
    const sel = document.getElementById("frVideo");
    sel.value = "V03";
    sel.dispatchEvent(new Event("change"));
    const rows = document.querySelectorAll("#frTable tr").length;
    const first = document.querySelector("#frTable tr td:nth-child(1)").textContent;
    const info = document.getElementById("frPager").textContent.replace(/\\s+/g, " ").trim();
    return { rows, first, info };
  })()`);
  check("按视频筛选逐帧表", filt.first === "V03" && filt.rows > 0,
    "行数 " + filt.rows + " · " + filt.info.slice(0, 26));

  // ---------- 数据集页：类别筛选 ----------
  const cls = await evaluate(`(() => {
    const s = document.getElementById("dsClass");
    s.value = "跌倒";
    s.dispatchEvent(new Event("change"));
    return new Promise(res => setTimeout(() => {
      const n = document.querySelectorAll("#dsTable tr").length;
      const badge = document.querySelector("#dsTable tr td:nth-child(3)").textContent.trim();
      res({ n, badge, count: document.getElementById("dsCount").textContent });
    }, 400));
  })()`);
  check("按类别筛选验收视频", cls.n === 5 && /跌倒/.test(cls.badge),
    cls.n + " 行 · " + cls.count);

  // ---------- 检测页：播放 / 事件跳转 / 模式 ----------
  const detReady = await goto("#detect,tcn,2", "() => { var m = document.getElementById('topModel'); var v = document.getElementById('v'); return !!m && /TCN/i.test(m.textContent) && !!v && v.readyState >= 1 && v.duration > 0.5; }");
  check("深链接切页 + TCN + 2.mp4 就绪", detReady === true, detReady ? "" : "等待超时");

  const play1 = await evaluate(`(() => {
    const v = document.getElementById("v");
    v.pause(); v.currentTime = 0;
    return { paused: v.paused, t: v.currentTime };
  })()`);
  const play2 = await evaluate(`(() => {
    document.getElementById("playPause").click();
    const v = document.getElementById("v");
    return { paused: v.paused, label: document.getElementById("playPauseText").textContent };
  })()`);
  check("播放按钮真的控制视频", play1.paused === true && play2.paused === false,
    "暂停→" + (play2.paused ? "暂停" : "播放") + "（按钮文字：" + play2.label + "）");

  const jump = await evaluate(`(() => {
    const v = document.getElementById("v");
    v.pause(); v.currentTime = 0;
    const before = v.currentTime;
    document.getElementById("nextEv").click();
    return { before, after: v.currentTime,
             tnow: document.getElementById("tnow").textContent };
  })()`);
  check("下一事件按钮跳到报警时刻", jump.after > 0.8,
    jump.before.toFixed(2) + "s → " + jump.after.toFixed(2) + "s");

  const mode = await evaluate(`(() => {
    const b = document.querySelector('#modesel button[data-mode="rule"]');
    b.click();
    return { active: document.querySelector("#modesel button.on").dataset.mode,
             top: document.getElementById("topModel").textContent.trim(),
             prob: document.getElementById("pfv").textContent };
  })()`);
  check("切回规则模式后概率区清空", mode.active === "rule" && mode.prob === "—",
    "顶栏=" + mode.top);

  const timeline = await evaluate(`(() => {
    const tl = document.getElementById("tl");
    const r = tl.getBoundingClientRect();
    tl.dispatchEvent(new MouseEvent("click", { clientX: r.left + r.width * 0.5, bubbles: true }));
    const v = document.getElementById("v");
    return { t: v.currentTime, dur: parseFloat(document.getElementById("dur").textContent) };
  })()`);
  check("时间轴点击跳转到中段", timeline.t > 0.5 && timeline.t < timeline.dur,
    timeline.t.toFixed(2) + "s / " + timeline.dur + "s");

  // ---------- 总览页：事件点击跳转 ----------
  const ovReady = await goto("#overview", "() => document.getElementById('pg-overview').classList.contains('on') && document.querySelectorAll('#ovEvents [data-vid]').length > 0");
  check("总览页事件列表已加载", ovReady === true, ovReady ? "" : "等待超时");
  const ov = await evaluate(`(() => {
    const ev = document.querySelector("#ovEvents [data-vid]");
    if (!ev) return { none: true };
    ev.click();
    return new Promise(res => setTimeout(() => {
      res({ page: document.getElementById("pg-detect").classList.contains("on"),
            t: document.getElementById("v").currentTime,
            name: document.getElementById("monName").textContent });
    }, 2500));
  })()`);
  check("总览页点击事件跳到检测页对应时刻",
    ov && ov.page === true && ov.t > 0.5,
    ov && !ov.none ? "视频 " + ov.name + " @ " + Number(ov.t).toFixed(2) + "s" : "无事件");

  const bad = results.filter((r) => !r.ok).length;
  console.log("\n" + (bad ? "存在失败（" + bad + " 项）" : "全部通过（" + results.length + " 项交互检查）"));
  ws.close();
  process.exit(bad ? 1 : 0);
}

main().catch((e) => {
  console.error("CDP 测试异常:", e);
  process.exit(2);
});
