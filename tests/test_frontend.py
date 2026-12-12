# -*- coding: utf-8 -*-
"""前端回归测试：UI 重构后仍须满足的静态与契约约束。

锁定三件事（都是本次重构真出过错的地方）：
    1. JS 里引用到的 DOM id 必须真的存在于 demo.html；
    2. JS 里调用的接口路径必须是 app.py 真实注册的路由（不能凭空造接口）；
    3. 前端不得依赖外网 CDN、不得用 Emoji 当图标、自定义类必须 fx- 前缀。

运行：  python tests/test_frontend.py [--strict]
退出码: 0 = 全部执行且通过；1 = 有失败；2 = 严格模式下有跳过（INCOMPLETE）
"""
import io
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from harness import make                         # noqa: E402

H = None


def check(cond, name, detail=""):
    return H.check(cond, name, detail)


def read(p):
    with io.open(p, encoding="utf-8") as f:
        return f.read()


def main():
    global H
    sys.stdout.reconfigure(encoding="utf-8")
    H = make("frontend", "前端契约")
    H.section("1. 文件与依赖")
    html_path = os.path.join(ROOT, "demo.html")
    check(os.path.isfile(html_path), "demo.html 存在")
    html = read(html_path)

    css = os.path.join(ROOT, "assets", "css", "app.css")
    vendor = os.path.join(ROOT, "assets", "vendor", "tabler", "tabler.min.css")
    lic = os.path.join(ROOT, "assets", "vendor", "tabler", "LICENSE")
    check(os.path.isfile(css), "设计系统 app.css 存在")
    check(os.path.isfile(vendor), "Tabler CSS 已本地化（不依赖 CDN）",
          "%d KB" % (os.path.getsize(vendor) // 1024))
    check(os.path.isfile(lic), "Tabler MIT LICENSE 随包保留")
    if os.path.isfile(lic):
        check("MIT" in read(lic).upper()[:600], "许可证文本确实是 MIT")

    js_files = ["core.js", "charts.js", "detect.js", "pages.js", "boot.js"]
    for f in js_files:
        p = os.path.join(ROOT, "assets", "js", f)
        check(os.path.isfile(p), "脚本存在 %s" % f)
        check(('assets/js/%s' % f) in html, "demo.html 正确引入 %s" % f)

    H.section("2. 无外网依赖 / 无 Emoji 图标")
    ext = re.findall(r'(?:src|href)="(https?:)?//[^"]+"', html)
    check(not ext, "demo.html 无外链资源", "发现 %d 处" % len(ext))
    joined = html + read(css)
    for f in js_files:
        joined += read(os.path.join(ROOT, "assets", "js", f))
    check("fonts.googleapis" not in joined and "@import url(http" not in joined,
          "样式不加载外部字体")
    emoji = re.findall(r"[\u2190-\u21FF\u2600-\u27BF\u2B00-\u2BFF\uFF0B\uFF5E]", html)
    # 允许 → ← 之外的功能符号一律禁止（历史版本用 ▤ ↻ ＋ ⤓ ⚠ 当图标）
    bad = [c for c in emoji if c not in "→←↑↓"]
    check(not bad, "不用符号/Emoji 充当功能图标", "发现 %r" % (set(bad) if bad else ""))

    H.section("3. JS 引用的 DOM id 都存在")
    ids_in_html = set(re.findall(r'id="([^"]+)"', html))
    # 运行时动态创建的节点（生成后才存在），单独登记
    dynamic = {"runbtn", "runbtn2"}     # 推理入口按状态动态生成（尚未运行 / 已有结果）
    refs = set()
    for f in js_files:
        s = read(os.path.join(ROOT, "assets", "js", f))
        refs |= set(re.findall(r'FX\.\$\(\s*"([A-Za-z][\w-]*)"\s*\)', s))
        refs |= set(re.findall(r'getElementById\(\s*"([A-Za-z][\w-]*)"\s*\)', s))
    missing = sorted(r for r in refs if r not in ids_in_html and r not in dynamic)
    check(not missing, "所有 id 引用都能在 demo.html 中找到",
          "缺失 %s" % missing if missing else "%d 个引用" % len(refs))

    H.section("4. 接口契约")
    app_src = read(os.path.join(ROOT, "app.py"))
    routes = set(re.findall(r'path == "(/api/[\w/]+)"', app_src))
    must = ["/api/ping", "/api/videos", "/api/jobs", "/api/job", "/api/acceptance",
            "/api/upload", "/api/process", "/api/scan", "/api/delete",
            "/api/infer", "/api/models", "/api/experiments", "/api/schema", "/api/system"]
    for r in must:
        check(r in routes, "路由仍注册：%s" % r)

    calls = set()
    for f in js_files:
        s = read(os.path.join(ROOT, "assets", "js", f))
        calls |= set(re.findall(r'(?:FX\.api|FX\.post|fetch)\(\s*"(api/[\w/]+)', s))
        calls |= set(re.findall(r'fetch\(\s*"api/job\?id=', s) and {"api/job"} or set())
    unknown = sorted(c for c in calls if "/" + c not in routes)
    check(not unknown, "JS 调用的接口都在后端注册",
          "未知 %s" % unknown if unknown else "%d 个调用" % len(calls))

    H.section("5. 样式规范")
    css_src = read(css)
    cls = set(re.findall(r"\.([A-Za-z][\w-]*)\s*[,{:\s]", css_src))
    # 状态修饰符只以 .fx-xxx.on / .fx-kpi-trend.up 这种复合选择器出现，
    # 永远不会单独作为类名使用（HTML 里也查过：没有裸 class="on"）。
    modifiers = {"on", "open", "up", "down"}
    non_prefixed = sorted(
        c for c in cls
        if not c.startswith("fx-") and not c.startswith("is-") and c not in modifiers
    )
    check(not non_prefixed, "自定义类名统一 fx- 前缀", "越界 %s" % non_prefixed[:6])
    # 状态修饰符（.on/.open/.up/.down）只允许出现在 .fx- 组件选择器之后，
    # 不允许以全局裸选择器形式定义，避免影响 Tabler 同名类
    selectors = re.findall(r"([^{}]+)\{", css_src)
    global_state = [
        s.strip() for s in selectors
        if re.match(r"^\.(on|open|up|down)\b", s.strip())
    ]
    check(not global_state, "状态修饰符没有定义成全局裸选择器", "越界 %s" % global_state[:4])
    # Tabler / Bootstrap 原生类不得在 app.css 里被重定义
    reserved = {"card", "btn", "table", "row", "col", "container", "navbar", "badge", "modal"}
    check(not (cls & reserved), "未覆写 Tabler/Bootstrap 原生类",
          "重叠 %s" % sorted(cls & reserved))
    check("--fx-" in css_src and css_src.count("var(--fx-") > 40,
          "颜色/间距/字号全部走 CSS 变量", "%d 处 var()" % css_src.count("var(--fx-"))

    H.section("6. 六页结构与关键交互入口")
    for page in ("overview", "detect", "dataset", "models", "experiments", "settings"):
        check(('id="pg-%s"' % page) in html, "页面存在：pg-%s" % page)
        check(('data-p="%s"' % page) in html, "侧边栏入口存在：%s" % page)
    for el, desc in (
        ("v", "原始视频"), ("vf", "特征视频"), ("tl", "动作时间轴"), ("log", "事件日志"),
        ("modesel", "算法选择"), ("probs", "三分类概率"), ("tabs", "视频库"),
        ("upbtn", "上传按钮"), ("scanbtn", "扫描按钮"), ("file", "文件选择"),
        ("dsTable", "数据集表"), ("frTable", "逐帧表"), ("modelCards", "模型卡片"),
        ("expBars", "实验条形图"), ("sysChecks", "依赖检查"),
    ):
        check(('id="%s"' % el) in html, "关键元素存在：%s（%s）" % (el, desc))

    # 所有按钮都必须绑定行为：静态按钮 id 要在 JS 里出现过
    btn_ids = re.findall(r'<button[^>]*id="([^"]+)"', html)
    js_all = "".join(read(os.path.join(ROOT, "assets", "js", f)) for f in js_files)
    dead = [b for b in btn_ids if ('"%s"' % b) not in js_all]
    check(not dead, "没有未绑定行为的按钮", "疑似装饰 %s" % dead if dead else "%d 个按钮" % len(btn_ids))

    return H.finish()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        if H is not None:
            H.crash(exc)
            sys.exit(H.finish())
        raise
