"""Pandas 实战 demo：以「多商家·多品类·多月份」销售数据为例。

覆盖：构造 DataFrame → 查看/筛选 → 分组聚合 → 透视表 → 排序/合并 → 可视化。
运行：python pandas_demo.py  （依赖 pandas + matplotlib）
"""

import pandas as pd
from pyecharts.charts import Bar
from pyecharts import options as opts

# ───────────────────────────── 1. 构造示例数据 ─────────────────────────────
# 用字典直接造数据；真实场景常见：pd.read_csv("sales.csv")
data = {
    "月份": ["1月", "1月", "1月", "2月", "2月", "2月", "3月", "3月", "3月"],
    "商家": ["商家A", "商家A", "商家B", "商家A", "商家B", "商家B", "商家A", "商家B", "商家B"],
    "品类": ["衬衫", "裤子", "衬衫", "裤子", "衬衫", "裤子", "衬衫", "衬衫", "裤子"],
    "销量": [120, 90, 80, 110, 95, 70, 130, 105, 88],
    "单价": [50, 80, 50, 50, 80, 80, 50, 50, 80],
}
df = pd.DataFrame(data)
print("=== 原始数据 ===")
print(df)

# ───────────────────────────── 2. 基本查看 ─────────────────────────────
print("\n=== info / describe ===")
print(df.info())
print(df.describe())  # 数值列的统计概览（count/mean/std/min/max...）

# ───────────────────────────── 3. 筛选 ─────────────────────────────
print("\n=== 筛选：销量 > 100 的行 ===")
print(df[df["销量"] > 100])

# 新增一列「销售额 = 销量 × 单价」
df["销售额"] = df["销量"] * df["单价"]
print("\n=== 新增「销售额」列后 ===")
print(df)

# ───────────────────────────── 4. 分组聚合 groupby ─────────────────────────────
print("\n=== 按商家分组，看总销量/总销售额 ===")
by_shop = df.groupby("商家").agg(总销量=("销量", "sum"), 总销售额=("销售额", "sum"))
print(by_shop)

print("\n=== 按「商家 + 品类」分组，平均销量 ===")
print(df.groupby(["商家", "品类"])["销量"].mean().unstack())  # unstack 转成二维表

# ───────────────────────────── 5. 透视表 pivot_table ─────────────────────────────
print("\n=== 透视表：行=月份，列=商家，值=销量之和 ===")
pivot = pd.pivot_table(df, values="销量", index="月份", columns="商家", aggfunc="sum", fill_value=0)
print(pivot)

# ───────────────────────────── 6. 排序 / 合并 ─────────────────────────────
print("\n=== 按销售额降序取 Top3 ===")
print(df.sort_values("销售额", ascending=False).head(3))

# 合并示例：把上面的商家汇总表并回原表（演示 merge）
summary = by_shop.reset_index().rename(columns={"总销量": "该商家总销量"})
merged = df.merge(summary, on="商家", how="left")
print("\n=== merge 后（每行带该商家总销量）===")
print(merged[["月份", "商家", "品类", "销量", "该商家总销量"]])

# ───────────────────────────── 7. 渲染成 HTML 报告（内嵌交互图 + 表格，不生成静态图片）─────────────────────────────
def with_seq(d):
    """复制 DataFrame 并在最前面插入从 1 开始的「序号」列，返回带序号的 HTML 表格。"""
    d = d.copy()
    d.insert(0, "序号", range(1, len(d) + 1))
    return d.to_html(index=False)


# 7a. 用透视表画「各月销量按商家」分组柱状图（pyecharts，浏览器内可交互）
bar = Bar()
bar.add_xaxis(pivot.index.tolist())
bar.set_colors(["#4f46e5", "#06b6d4"])  # 调色板：两个商家各一色
for shop in pivot.columns:
    bar.add_yaxis(
        shop,
        [int(v) for v in pivot[shop].tolist()],
        bar_width="25%",                  # 柱宽（add_yaxis 参数）
        gap="30%",                        # 同月份两商家柱间距
        itemstyle_opts=opts.ItemStyleOpts(
            opacity=0.9,
            # border_radius=[6, 6, 0, 0],   # 顶部圆角
            border_color="#312e81",
        ),
    )
bar.set_series_opts(
    label_opts=opts.LabelOpts(is_show=True, position="top", color="#333", formatter="{c}"),
)

bar.set_global_opts(
    title_opts=opts.TitleOpts(title="各月销量对比（按商家）", pos_left="center"),
    tooltip_opts=opts.TooltipOpts(trigger="axis", axis_pointer_type="shadow"),
    xaxis_opts=opts.AxisOpts(name="月份", axislabel_opts=opts.LabelOpts(color="#666")),
    yaxis_opts=opts.AxisOpts(
        name="销量",
        splitline_opts=opts.SplitLineOpts(
            is_show=True, linestyle_opts=opts.LineStyleOpts(type_="dashed", color="#eee")
        ),
    ),
)
chart_html = bar.render_embed()  # 返回可在 HTML 中直接嵌入的 <div>+<script>

# 7b. 拼装 HTML（图在前，表格在后，卡片式美化）
parts = []
parts.append("<h2>各月销量对比（交互图）</h2>" + chart_html)
parts.append("<h2>1. 原始数据</h2>" + with_seq(df))
parts.append("<h2>2. 按商家汇总（总销量 / 总销售额）</h2>" + with_seq(by_shop.reset_index()))
parts.append("<h2>3. 透视表：各月 × 商家 销量</h2>" + pivot.reset_index().to_html(index=False))
parts.append("<h2>4. 销售额 Top3</h2>" + with_seq(df.sort_values("销售额", ascending=False).head(3)))
parts.append("<h2>5. 合并后（每行带该商家总销量）</h2>"
             + with_seq(merged[["月份", "商家", "品类", "销量", "该商家总销量"]]))


style = """
:root{--primary:#4f46e5;--bg:#f1f5f9}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:#1e293b;
     font-family:system-ui,'Microsoft YaHei',sans-serif}
.header{background:linear-gradient(135deg,#4f46e5,#06b6d4);color:#fff;padding:34px 24px}
.header h1{margin:0;font-size:28px;font-weight:700}
.header p{margin:8px 0 0;opacity:.85;font-size:14px}
.wrap{max-width:960px;margin:24px auto;padding:0 16px}
.card{background:#fff;border-radius:14px;box-shadow:0 4px 16px rgba(0,0,0,.06);
      padding:20px 24px;margin-bottom:20px}
.card h2{margin:0 0 14px;color:var(--primary);font-size:18px;
        border-left:4px solid var(--primary);padding-left:10px}
table{width:100%;border-collapse:collapse;font-size:14px}
th,td{padding:10px 12px;text-align:left;border-bottom:1px solid #e2e8f0}
thead th{background:#eef2ff;color:#3730a3;font-weight:600}
tbody tr:nth-child(even){background:#f8fafc}
tbody tr:hover{background:#e0e7ff}
.footer{text-align:center;color:#94a3b8;font-size:13px;padding:24px}
"""

html_doc = (
    "<!DOCTYPE html><html lang='zh-CN'><head>"
    "<meta charset='utf-8'>"
    "<meta name='viewport' content='width=device-width,initial-scale=1'>"
    "<title>Pandas Demo</title><style>" + style + "</style></head>"
    "<body>"
    "<div class='header'>"
    "<h1>Pandas 销售数据分析报告</h1>"
    "<p>由 pandas + pyecharts 自动生成</p>"
    "</div>"
    "<div class='wrap'>"
    + "".join(f"<div class='card'>{p}</div>" for p in parts)
    + "</div>"
    "<div class='footer'>Pandas Demo Report · 仅供演示</div>"
    "</body></html>"
)
with open("pandas_demo.html", "w", encoding="utf-8") as f:
    f.write(html_doc)

# 7c. 导出 Excel（多 sheet）
with pd.ExcelWriter("pandas_demo.xlsx", engine="openpyxl") as xw:
    df.to_excel(xw, sheet_name="原始数据", index=False)
    by_shop.to_excel(xw, sheet_name="商家汇总")
    pivot.to_excel(xw, sheet_name="透视表")
    merged[["月份", "商家", "品类", "销量", "该商家总销量"]].to_excel(xw, sheet_name="合并后", index=False)

print("\n完成，已生成 pandas_demo.html（含交互图）与 pandas_demo.xlsx")
