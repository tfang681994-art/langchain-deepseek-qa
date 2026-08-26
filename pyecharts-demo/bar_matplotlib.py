import matplotlib.pyplot as plt

# 让中文正常显示（Windows 自带 SimHei；Linux/macOS 换成对应字体或删掉这两行）
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial"]
plt.rcParams["axes.unicode_minus"] = False  # 正常显示负号

x = ["衬衫", "毛衣", "领带", "裤子", "风衣", "高跟鞋", "袜子"]
shop_a = [114, 55, 27, 101, 125, 27, 105]
shop_b = [57, 134, 137, 129, 145, 60, 49]

xi = list(range(len(x)))   # 类别位置
width = 0.35               # 柱宽

fig, ax = plt.subplots(figsize=(8, 5))
ax.bar([p - width / 2 for p in xi], shop_a, width, label="商家A")
ax.bar([p + width / 2 for p in xi], shop_b, width, label="商家B")

ax.set_xticks(xi)
ax.set_xticklabels(x)
ax.set_ylabel("销量")
ax.set_title("某商场销售情况")
ax.legend()

plt.tight_layout()
plt.savefig("bar_matplotlib.png", dpi=120)  # 同时存一张图
plt.show()                                   # 弹窗（无界面环境为 no-op）
