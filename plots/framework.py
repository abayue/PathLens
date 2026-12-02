from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import Arc, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
figure_path = Path(__file__).with_name("figure6.png")

INK = "#1B2635"
TEAL = "#009C9A"
BLUE = "#287DE0"
GREEN = "#18834E"
PURPLE = "#8250B6"
GOLD = "#C4820D"
RED = "#D83243"
GRAY = "#616C78"
DASH = (0, (3.6, 2.5))
OFFLINE = ("关系概率推断", "特征树训练", "检测阈值选定")
ONLINE = ("路径提取清洗", "直接告警判定", "待审路径筛选", "候选路径审核", "检测结果输出")


def text(ax, x, y, label, size=11, color=INK, *, va="center", **options):
    return ax.text(x, y, label, fontsize=size, color=color, ha="center", va=va, **options)


def arrow(ax, start, end, color=INK, *, dashed=False, linewidth=1.38):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=12.0, shrinkA=0, shrinkB=0,
        linewidth=linewidth, color=color, linestyle=DASH if dashed else "-", zorder=3,
    ))


def line(ax, points, color, *, dashed=False, linewidth=1.38, zorder=2):
    x, y = zip(*points, strict=True)
    ax.plot(x, y, color=color, linewidth=linewidth, zorder=zorder,
            linestyle=DASH if dashed else "-", solid_capstyle="round")


def router(ax, x, y):
    width = .94
    ax.add_patch(Rectangle((x - width / 2, y - .31), width, .60,
                           facecolor="white", edgecolor=BLUE, linewidth=1.45))
    ax.add_patch(Ellipse((x, y - .31), width, .27,
                         facecolor="white", edgecolor=BLUE, linewidth=1.45))
    ax.add_patch(Ellipse((x, y + .29), width, .27,
                         facecolor=BLUE, edgecolor=BLUE, linewidth=1.45))
    for dx, dy in ((-.27, 0), (.27, 0), (0, -.085), (0, .085)):
        ax.add_patch(FancyArrowPatch(
            (x, y + .29), (x + dx, y + .29 + dy), arrowstyle="-|>",
            mutation_scale=5, color="white", linewidth=.85, shrinkA=0, shrinkB=0,
        ))


def scan_paths(ax, x, y):
    for row, vertical in enumerate((.29, 0, -.29)):
        color = BLUE if row == 1 else "#79A9DF"
        y_pos = y + vertical
        line(ax, [(x - .91, y_pos), (x + .91, y_pos)], color)
        for horizontal in (-.91, -.30, .30, .91):
            ax.plot(x + horizontal, y_pos, marker="o", markersize=4.5, zorder=4,
                    markerfacecolor=color if row == 1 else "white",
                    markeredgecolor=color, markeredgewidth=.9)
    ax.add_patch(Rectangle((x - .40, y - .40), .80, .80, zorder=5,
                           fill=False, edgecolor=BLUE, linestyle=DASH, linewidth=1.2))


def funnel(ax, x, y):
    points = [(-.62, .35), (.62, .35), (.20, -.12), (.20, -.40), (-.18, -.53), (-.18, -.12)]
    ax.add_patch(Polygon([(x + dx, y + dy) for dx, dy in points], closed=True,
                         facecolor="white", edgecolor=GREEN, linewidth=1.65))
    for delta in (-.33, 0, .33):
        ax.plot(x + delta, y + .52, marker="v", markersize=4.2, color=GREEN)


def sliders(ax, x, y):
    for vertical, offset in zip((.28, 0, -.28), (-.25, .22, -.05), strict=True):
        line(ax, [(x - .53, y + vertical), (x + .53, y + vertical)], GOLD, linewidth=1.45)
        line(ax, [(x + offset, y + vertical - .12), (x + offset, y + vertical + .12)],
             GOLD, linewidth=1.8)


def outcome(ax, x, y, message, foreground, background):
    ax.add_patch(FancyBboxPatch(
        (x - .81, y - .24), 1.62, .48, boxstyle="round,pad=0.00,rounding_size=.12",
        linewidth=.95, edgecolor=foreground, facecolor=background, zorder=4,
    ))
    text(ax, x, y, message, 11.5, foreground, zorder=5)


def draw_relationship_table(ax, x, y, color):
    width, height = .80, .63
    ax.add_patch(Rectangle((x - width / 2, y - height / 2), width, height,
                           fc="white", ec=color, lw=1.25))
    for yy in (y - height / 2, y - height / 2 + .15):
        ax.add_patch(Arc((x, yy), width, .19, theta1=180, theta2=360,
                         color=color, lw=1.15))
    ax.add_patch(Ellipse((x, y + height / 2), width, .19,
                         fc="white", ec=color, lw=1.25))


def draw_tree(ax, x, y, scale, color, secondary):
    positions = [(0, .43), (-.34, .08), (.34, .08), (-.51, -.27),
                 (-.17, -.27), (.17, -.27), (.51, -.27)]
    points = np.asarray(positions) * scale + (x, y)
    emphasis = {(0, 2), (2, 5)}
    for parent, child in ((0, 1), (0, 2), (1, 3), (1, 4), (2, 5), (2, 6)):
        segment = points[[parent, child]]
        active = (parent, child) in emphasis
        ax.plot(segment[:, 0], segment[:, 1], color=color if active else secondary,
                lw=1.40 if active else 1.03)
    for index, (px, py) in enumerate(points):
        ax.plot(px, py, marker="s" if index >= 3 else "o", ms=4.4,
                mfc=color if index in {0, 2, 5} else "white",
                mec=color, mew=.9)


def draw():
    fig, ax = plt.subplots(figsize=(10.5, 5.35))
    fig.subplots_adjust(left=.015, right=.992, top=.982, bottom=.025)
    ax.set(xlim=(0, 17.05), ylim=(.72, 9.08))
    ax.axis("off")

    ax.text(.16, 8.83, "离线准备", fontsize=13.5, color=INK, va="center")
    rel_x, fit_x, cut_x = 4.12, 8.30, 12.43
    preparations = (
        (rel_x, OFFLINE[0], TEAL, "历史 BGP 路径", "AS 概率关系表"),
        (fit_x, OFFLINE[1], PURPLE, "带标记的 AS 路径", "计算 15 项路径特征，训练特征树"),
        (cut_x, OFFLINE[2], GOLD, "检查漏报数和平均误报率", "固定检测阈值"),
    )
    for x, name, color, data, result in preparations:
        text(ax, x, 8.44, name, 14.0, color)
        text(ax, x, 7.06, data, 10.7)
        text(ax, x, 6.70, result, 11.1, color)
    draw_relationship_table(ax, rel_x, 7.72, TEAL)
    sliders(ax, cut_x, 7.72)
    draw_tree(ax, fit_x, 7.72, 1.13, PURPLE, "#BBA6D3")

    arrow(ax, (4.86, 7.72), (7.51, 7.72), TEAL)
    text(ax, 6.18, 8.02, "查询 AS 概率关系表", 10.3, TEAL)
    arrow(ax, (9.12, 7.72), (11.70, 7.72), PURPLE)
    text(ax, 10.41, 8.02, "使用已训练的特征树", 10.3, PURPLE)

    line(ax, [(.16, 6.23), (16.64, 6.23)], "#B6C0CB", dashed=True, linewidth=.85, zorder=1)
    ax.text(.16, 5.94, "在线检测", fontsize=13.5, color=INK, va="center")
    arrow(ax, (rel_x, 6.46), (rel_x, 5.09), TEAL, dashed=True, linewidth=1.10)
    audit_link_x = 11.88
    line(ax, [(fit_x, 6.46), (fit_x, 5.95), (audit_link_x, 5.95)], PURPLE, dashed=True, linewidth=1.10)
    arrow(ax, (audit_link_x, 5.95), (audit_link_x, 5.09), PURPLE, dashed=True, linewidth=1.10)
    bus_y = 5.64
    line(ax, [(cut_x, 6.46), (cut_x, bus_y), (12.0, bus_y)], GOLD, dashed=True, linewidth=1.10)
    line(ax, [(11.76, bus_y), (5.45, bus_y)], GOLD, dashed=True, linewidth=1.10)
    for x in (5.45, 8.30, 11.31):
        arrow(ax, (x, bus_y), (x, 5.09), GOLD, dashed=True, linewidth=1.10)

    input_x, scan_x, sift_x, audit_x, output_x = 1.38, 4.78, 8.30, 11.87, 15.26
    centers = (input_x, scan_x, sift_x, audit_x, output_x)
    for x, name, color in zip(centers, ONLINE, (BLUE, BLUE, GREEN, PURPLE, INK), strict=True):
        text(ax, x, 4.83, name, 13.1, color)

    icon_y = 3.95
    router(ax, input_x, icon_y)
    scan_paths(ax, scan_x, icon_y)
    funnel(ax, sift_x, icon_y)
    draw_tree(ax, audit_x, icon_y, 1.23, PURPLE, "#BBA6D3")
    details = (
        (input_x, "BGP 更新（MRT）\n提取并清洗 AS 路径"),
        (scan_x, "查表评分，记录关系缺失\n更新路径最低分\n按链路总数选择阈值"),
        (sift_x, "结合最低分和关系缺失\n原始最低分或补偿分数\n低于 0.275 时入选"),
        (audit_x, "特征树综合三类特征\n审核候选路径"),
    )
    for x, label in details:
        text(ax, x, 3.31, label, 10.5, va="top", linespacing=1.3)

    arrow(ax, (2.02, icon_y), (3.63, icon_y))
    arrow(ax, (5.91, icon_y), (7.50, icon_y))
    arrow(ax, (9.09, icon_y), (11.02, icon_y))
    text(ax, 2.82, 4.22, "AS_PATH", 9.5)
    text(ax, 6.70, 4.22, "未直接告警", 10.0)
    text(ax, 10.06, 4.22, "候选路径", 10.0)

    alarm_y, no_alarm_y = 4.12, 3.42
    outcome(ax, output_x, alarm_y, "告警", RED, "#FCEFF0")
    outcome(ax, output_x, no_alarm_y, "未告警", GRAY, "#F0F3F5")
    text(ax, output_x, 2.88, "路径级泄露判定", 10.7)
    text(ax, output_x, 2.37, "记录检测版本\n供管理者复核告警", 9.9, linespacing=1.25)

    # The two tree outcomes use the left side of the output, leaving its right
    # side for the early exits from direct detection and candidate screening.
    junction = 12.74
    line(ax, [(12.52, icon_y), (junction, icon_y)], INK)
    line(ax, [(junction, no_alarm_y), (junction, alarm_y)], INK)
    arrow(ax, (junction, alarm_y), (14.43, alarm_y), RED)
    arrow(ax, (junction, no_alarm_y), (14.43, no_alarm_y), GRAY)
    text(ax, 13.57, 4.38, "审核分数 ≥ 0.80", 9.4, RED)
    text(ax, 13.57, 3.68, "审核分数 < 0.80", 9.4, GRAY)

    line(ax, [(scan_x, 2.36), (scan_x, 1.12), (16.78, 1.12), (16.78, alarm_y)], RED)
    arrow(ax, (16.78, alarm_y), (16.10, alarm_y), RED)
    line(ax, [(sift_x, 2.36), (sift_x, 1.86), (16.47, 1.86), (16.47, no_alarm_y)], GRAY)
    arrow(ax, (16.47, no_alarm_y), (16.10, no_alarm_y), GRAY)
    white_label = dict(facecolor="white", edgecolor="none", pad=1.5)
    text(ax, 8.44, 1.12, "最低分低于适用阈值，提前结束扫描", 10.7, RED, bbox=white_label, zorder=5)
    text(ax, 10.93, 1.86, "未进入候选集合", 10.7, GRAY, bbox=white_label, zorder=5)

    labels = [artist.get_text().strip() for artist in ax.texts]
    assert all(labels.count(label) == 1 for label in OFFLINE + ONLINE)
    fig.savefig(figure_path, dpi=270, facecolor="white")
    fig.savefig(figure_path.with_suffix(".svg"))
    plt.close(fig)
