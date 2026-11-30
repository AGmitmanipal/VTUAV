import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt


def generate_birdsai_yolo11_architecture_diagram(
    output_path="outputs/birdsai_yolo11_vtuav_architecture.png",
):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    fig, ax = plt.subplots(figsize=(15, 10), dpi=300)
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 10)
    ax.axis("off")
    fig.patch.set_facecolor("#0f172a")

    def draw_box(x, y, w, h, text, color="#1e293b", edge="#38bdf8", text_color="#f8fafc", font_sz=9.5):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.18", facecolor=color, edgecolor=edge, linewidth=2
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2.0,
            y + h / 2.0,
            text,
            color=text_color,
            fontsize=font_sz,
            weight="bold",
            ha="center",
            va="center",
            multialignment="center",
        )

    def draw_arrow(x1, y1, x2, y2, color="#38bdf8"):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(facecolor=color, edgecolor=color, arrowstyle="->", lw=2),
        )

    # Title
    ax.text(
        7.5,
        9.55,
        "VTUAV — BIRDSAI Custom YOLO11 Architecture",
        color="#f8fafc",
        fontsize=17,
        weight="bold",
        ha="center",
    )
    ax.text(
        7.5,
        9.15,
        "EMA · C2f_EMA · CBAM + LKA · 4-Head Detection (P2-P5) · TTA & Grad-CAM XAI",
        color="#94a3b8",
        fontsize=10.5,
        ha="center",
    )

    # Input
    draw_box(0.4, 7.6, 2.2, 0.85, "Input Frame\n(3 x 640 x 640)\nVTUAV Aerial", color="#0284c7", edge="#38bdf8")

    # Backbone column (P1 -> P5)
    draw_box(0.4, 6.2, 2.2, 0.8, "Stem + P2/4\nConv [64,128]\n+ C2f_EMA [128] (L2)", color="#1e293b", edge="#38bdf8")
    draw_box(0.4, 4.8, 2.2, 0.8, "Stage P3/8\nConv [256]\n+ C2f_EMA [256] (L4)", color="#1e293b", edge="#38bdf8")
    draw_box(0.4, 3.3, 2.2, 0.9, "Stage P4/16\nConv [512] + C2f_EMA\n+ CBAM_LKA [512] (L7)", color="#0f766e", edge="#2dd4bf")
    draw_box(0.4, 1.8, 2.2, 0.9, "Stage P5/32\nConv [512] + C2f_EMA\n+ CBAM_LKA [512] (L10)", color="#0f766e", edge="#2dd4bf")

    draw_arrow(1.5, 7.6, 1.5, 7.0)
    draw_arrow(1.5, 6.2, 1.5, 5.6)
    draw_arrow(1.5, 4.8, 1.5, 4.2)
    draw_arrow(1.5, 3.3, 1.5, 2.7)

    # Top-Down FPN Neck
    draw_box(4.2, 1.85, 2.6, 0.8, "Top-Down P4 Fuse\nUpsample(L10)+Concat(L7)\n-> C2f_EMA [512] (L13)", color="#334155", edge="#a78bfa")
    draw_box(4.2, 3.35, 2.6, 0.8, "Top-Down P3 Fuse\nUpsample(L13)+Concat(L4)\n-> C2f_EMA [256] (L16)", color="#334155", edge="#a78bfa")
    draw_box(4.2, 6.2, 2.6, 0.8, "Top-Down P2/4 Fuse\nUpsample(L16)+Concat(L2)\n-> C2f_EMA [128] (L19)", color="#4338ca", edge="#818cf8")

    draw_arrow(2.6, 2.25, 4.2, 2.25, color="#a78bfa")
    draw_arrow(2.6, 3.75, 4.2, 2.5, color="#a78bfa")
    draw_arrow(5.5, 2.65, 5.5, 3.35, color="#a78bfa")
    draw_arrow(2.6, 5.2, 4.2, 3.9, color="#a78bfa")
    draw_arrow(5.5, 4.15, 5.5, 6.2, color="#a78bfa")
    draw_arrow(2.6, 6.6, 4.2, 6.6, color="#a78bfa")

    # Bottom-Up PAN Neck
    draw_box(8.1, 4.8, 2.7, 0.8, "Bottom-Up P3/8\nConv(L19)+Concat(L16)\n-> C2f_EMA [256] (L22)", color="#b45309", edge="#fbbf24")
    draw_box(8.1, 3.35, 2.7, 0.8, "Bottom-Up P4/16\nConv(L22)+Concat(L13)\n-> C2f_EMA [512] (L25)", color="#b45309", edge="#fbbf24")
    draw_box(8.1, 1.85, 2.7, 0.8, "Bottom-Up P5/32\nConv(L25)+Concat(L10)\n-> C2f_EMA [512] (L28)", color="#b45309", edge="#fbbf24")

    draw_arrow(6.8, 6.4, 8.1, 5.3, color="#fbbf24")
    draw_arrow(6.8, 3.9, 8.1, 5.1, color="#fbbf24")
    draw_arrow(9.45, 4.8, 9.45, 4.15, color="#fbbf24")
    draw_arrow(6.8, 2.35, 8.1, 3.6, color="#fbbf24")
    draw_arrow(9.45, 3.35, 9.45, 2.65, color="#fbbf24")

    # 4-Head Detect
    draw_box(11.9, 3.5, 2.6, 2.0, "4-Head Detect (L29)\n\nP2/4  [L19] (Tiny)\nP3/8  [L22] (Small)\nP4/16 [L25] (Medium)\nP5/32 [L28] (Large)\n\nClass: human (nc=1)", color="#15803d", edge="#4ade80", font_sz=9.5)

    draw_arrow(6.8, 6.6, 11.9, 5.1, color="#4ade80")
    draw_arrow(10.8, 5.2, 11.9, 4.7, color="#4ade80")
    draw_arrow(10.8, 3.75, 11.9, 4.2, color="#4ade80")
    draw_arrow(10.8, 2.25, 11.9, 3.8, color="#4ade80")

    # Custom Registered Module Legend
    draw_box(
        4.2,
        0.4,
        10.3,
        0.9,
        "Registered Custom Modules (models/birdsai_yolo11.py): EMA · C2f_EMA · CBAM · LKA · CBAM_LKA · BiFPN · ASFF\nGrad-CAM XAI Hooks: Backbone Layers 7 & 10 (CBAM_LKA)  |  Inference: Test-Time Augmentation (TTA)",
        color="#1e293b",
        edge="#64748b",
        font_sz=9,
    )

    plt.tight_layout()
    plt.savefig(output_path, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)
    print(f"Architecture diagram successfully saved to '{output_path}'.")


if __name__ == "__main__":
    generate_birdsai_yolo11_architecture_diagram()
