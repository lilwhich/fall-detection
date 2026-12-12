// 用 CDP 驱动无头 Edge，验证真实点击行为（分页 / 播放 / 事件跳转 / 筛选）
// node cdp_test.js
const BASE = "http://127.0.0.1:8765/demo.html";
const CDP = "http://127.0.0.1:9333";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function main() {
  const list = await (await fetch(CDP + "/json/list")).json();
  const page = list.find((t) => t.type === "page");
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  let id = 0;
  const pending = new Map();

  ws.addEventListener("message", (ev) => {
    const msg = JSON.parse(ev.data);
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
  const check = (name, ok, detail) => {
    results.push({ name, ok, detail });
    console.log((ok ? "  PASS  " : "  FAIL  ") + name + (detail ? "（" + detail + "）" : ""));
  };

  await send("Page.enable");
  await send("Runtime.enable");

  // ---------- 数据集页：分页 ----------
  await send("Page.navigate", { url: BASE + "#dataset" });
  await sleep(3500);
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
  await send("Page.navigate", { url: BASE + "#detect,tcn,2" });
  await sleep(4000);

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
  await send("Page.navigate", { url: BASE + "#overview" });
  await sleep(3000);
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
