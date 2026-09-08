"""Generate all 4 publication figures for ESP-DTS manuscript with pristine layout and typography."""
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

os.makedirs("figures", exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "figure.titlesize": 12,
})

# =========================================================================
# FIGURE 1: Two-Layer Architecture & Synchronous Execution Timeline
# =========================================================================
def generate_fig1():
    fig = plt.figure(figsize=(11.5, 6.6), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 0.95], hspace=0.40)

    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # ---------------------------------------------------------------------
    # PANEL (a): Two-Layer Symmetry Management Architecture
    # ---------------------------------------------------------------------
    ax1.set_xlim(0, 11.5)
    ax1.set_ylim(0, 5.2)
    ax1.axis("off")
    ax1.set_title("(a) Architectural Decoupling: Two-Layer Symmetry Management",
                  fontsize=11.5, fontweight="bold", pad=12, loc="left")

    # Layer 1 Card (Search Representation)
    w_card = 4.6
    h_card = 4.7
    y_card = 0.2
    x1 = 0.3
    
    # Outer frame
    ax1.add_patch(patches.FancyBboxPatch((x1, y_card), w_card, h_card, boxstyle="round,pad=0.12",
                                         ec="#1f4e79", fc="#f4f8fb", lw=1.8))
    # Full header banner
    ax1.add_patch(patches.FancyBboxPatch((x1 + 0.1, y_card + h_card - 0.62), w_card - 0.2, 0.52,
                                         boxstyle="round,pad=0.06", ec="#1f4e79", fc="#1f4e79", lw=1))
    ax1.text(x1 + w_card/2.0, y_card + h_card - 0.36, "Layer 1: Permutation-Equivariant Search",
             ha="center", va="center", color="white", fontweight="bold", fontsize=10)

    # Subtitle
    ax1.text(x1 + w_card/2.0, 3.98, "PE-PUCT Decentralized Tree Search",
             ha="center", va="center", color="#0d233a", fontweight="bold", fontsize=9.2)

    # Bullet points
    bullets1 = [
        ("• Permutation-Equivariant Tree Policy:", "Evaluates PUCT score without agent ID"),
        ("• Coupled Random Tape:", "BLAKE2b hash stream keyed by token"),
        ("• Invariant Tie-Breaking:", r"Spatial symbols ($P_\sigma a = a$, physical invariant)"),
        ("• Finite Search Budget:", r"Audited $B = 8$ simulations/step"),
    ]
    y_text = 3.60
    for b_title, b_desc in bullets1:
        ax1.text(x1 + 0.25, y_text, b_title, ha="left", va="center", fontsize=8.2, fontweight="bold", color="#1a365d")
        ax1.text(x1 + 0.45, y_text - 0.20, b_desc, ha="left", va="center", fontsize=8.0, color="#2c3e50")
        y_text -= 0.43

    # Math Callout Box
    ax1.add_patch(patches.FancyBboxPatch((x1 + 0.25, 0.42), w_card - 0.5, 1.12, boxstyle="round,pad=0.08",
                                         ec="#2980b9", fc="#e8f4f8", lw=1.2))
    ax1.text(x1 + w_card/2.0, 1.15, r"$\mathbf{\Pi}^B(P_\sigma z_t;\, P_\sigma \boldsymbol{\omega}) = P_\sigma \mathbf{\Pi}^B(z_t;\, \boldsymbol{\omega})$",
             ha="center", va="center", fontsize=9.2, fontweight="bold", color="#1a5276")
    ax1.text(x1 + w_card/2.0, 0.70, "Theorem 1 (Pathwise Permutation Equivariance)",
             ha="center", va="center", fontsize=8.0, fontweight="bold", color="#2980b9")


    # Layer 2 Card (Spatial Arbitration)
    x2 = 6.6
    ax1.add_patch(patches.FancyBboxPatch((x2, y_card), w_card, h_card, boxstyle="round,pad=0.12",
                                         ec="#843c0c", fc="#fdfaf6", lw=1.8))
    # Full header banner
    ax1.add_patch(patches.FancyBboxPatch((x2 + 0.1, y_card + h_card - 0.62), w_card - 0.2, 0.52,
                                         boxstyle="round,pad=0.06", ec="#843c0c", fc="#843c0c", lw=1))
    ax1.text(x2 + w_card/2.0, y_card + h_card - 0.36, "Layer 2: Exchangeable Spatial Arbitration",
             ha="center", va="center", color="white", fontweight="bold", fontsize=10)

    # Subtitle
    ax1.text(x2 + w_card/2.0, 3.98, "Constructive ELRP Finite-State Machine",
             ha="center", va="center", color="#4a2204", fontweight="bold", fontsize=9.2)

    # Bullet points
    bullets2 = [
        ("• Constructive PREPARE FSM:", "Active clearance before HOLD grant"),
        ("• Safe Blocker Staging:", "Yield into designated non-conflicting cells"),
        ("• Continuous Contention Tokens:", r"$\xi_i \sim \mathrm{Uniform}(0,1)$ (float32)"),
        ("• Bounded Lease Timeout:", r"Enforces $T_{\mathrm{lease}} = 8$ steps"),
    ]
    y_text = 3.60
    for b_title, b_desc in bullets2:
        ax1.text(x2 + 0.25, y_text, b_title, ha="left", va="center", fontsize=8.2, fontweight="bold", color="#6e2c00")
        ax1.text(x2 + 0.45, y_text - 0.20, b_desc, ha="left", va="center", fontsize=8.0, color="#5d4037")
        y_text -= 0.43

    # Math Callout Box
    ax1.add_patch(patches.FancyBboxPatch((x2 + 0.25, 0.42), w_card - 0.5, 1.12, boxstyle="round,pad=0.08",
                                         ec="#d35400", fc="#fbeee6", lw=1.2))
    ax1.text(x2 + w_card/2.0, 1.15, r"$T_{\mathrm{clear}} \leq |\Gamma_r(t_0)| \cdot (T_{\mathrm{prepare}}^{\max} + T_{\mathrm{service}})$",
             ha="center", va="center", fontsize=9.0, fontweight="bold", color="#784212")
    ax1.text(x2 + w_card/2.0, 0.70, "Theorem 2 (Constructive Resource Clearance)",
             ha="center", va="center", fontsize=8.0, fontweight="bold", color="#ba4a00")


    # Center Coordination Channel (between x=4.9 and 6.6)
    # Upper: Proposal L1 -> L2 (segmented arrow through badge)
    ax1.add_patch(patches.FancyArrowPatch((4.9, 3.2), (5.12, 3.2), arrowstyle="->",
                                         mutation_scale=11, color="#5b2c6f", lw=2.0))
    ax1.add_patch(patches.FancyBboxPatch((5.12, 2.82), 1.26, 0.76, boxstyle="round,pad=0.06",
                                         ec="#5b2c6f", fc="#f4ecf7", lw=1.2))
    ax1.text(5.75, 3.2, "Proposed Action\n" + r"$a_i^{\mathrm{prop}} = \mathbf{pv}[0]$",
             ha="center", va="center", fontsize=7.2, fontweight="bold", color="#512e5f")
    ax1.add_patch(patches.FancyArrowPatch((6.38, 3.2), (6.6, 3.2), arrowstyle="->",
                                         mutation_scale=11, color="#5b2c6f", lw=2.0))

    # Lower: Arbitration L2 -> L1 (segmented arrow through badge)
    ax1.add_patch(patches.FancyArrowPatch((6.6, 1.8), (6.38, 1.8), arrowstyle="->",
                                         mutation_scale=11, color="#196f3d", lw=2.0))
    ax1.add_patch(patches.FancyBboxPatch((5.12, 1.42), 1.26, 0.76, boxstyle="round,pad=0.06",
                                         ec="#196f3d", fc="#eafaf1", lw=1.2))
    ax1.text(5.75, 1.8, "Arbitrated Action\n" + r"$a_i(t) \in \mathcal{A}$",
             ha="center", va="center", fontsize=7.2, fontweight="bold", color="#145a32")
    ax1.add_patch(patches.FancyArrowPatch((5.12, 1.8), (4.9, 1.8), arrowstyle="->",
                                         mutation_scale=11, color="#196f3d", lw=2.0))


    # ---------------------------------------------------------------------
    # PANEL (b): Synchronous Execution Timeline
    # ---------------------------------------------------------------------
    ax2.set_xlim(0, 11.5)
    ax2.set_ylim(0, 2.3)
    ax2.axis("off")
    ax2.set_title(r"(b) Synchronous Execution Timeline at Timestep $t$ ($17+K$ Byte Transmission Payload)",
                  fontsize=11.5, fontweight="bold", pad=10, loc="left")

    timeline_steps = [
        ("Step 1", "Message Ingest", "Receive $\\mathcal{M}_i(t)$;\nbuild observation"),
        ("Step 2", "Action Proposal", "Peek queue $\\mathcal{Q}_i$ or\nrun PE-PUCT"),
        ("Step 3", "ELRP Arbitration", "PREPARE FSM;\ncheck winner & yield"),
        ("Step 4", "Physical Move", "Execute $a_i(t)$;\nobserve next state"),
        ("Step 5", "State Advance", "Pop commitment;\nadvance timers"),
        ("Step 6", "Packet Broadcast", "Serialize $m_i(t)$;\nwire: $17+K$ bytes"),
    ]

    num_steps = len(timeline_steps)
    step_w = 1.58
    gap = 0.30
    x_start = 0.25

    for idx, (p_tag, title, desc) in enumerate(timeline_steps):
        bx = x_start + idx * (step_w + gap)
        
        # Outer card
        ax2.add_patch(patches.FancyBboxPatch((bx, 0.12), step_w, 1.92, boxstyle="round,pad=0.08",
                                             ec="#117a65", fc="#e8f8f5", lw=1.4))
        
        # Top header strip
        ax2.add_patch(patches.FancyBboxPatch((bx + 0.08, 1.62), step_w - 0.16, 0.32, boxstyle="round,pad=0.04",
                                             ec="#117a65", fc="#117a65", lw=0.8))
        ax2.text(bx + step_w / 2.0, 1.78, p_tag, ha="center", va="center",
                 color="white", fontweight="bold", fontsize=7.8)
        
        # Main title
        ax2.text(bx + step_w / 2.0, 1.30, title, ha="center", va="center",
                 fontweight="bold", color="#0e6251", fontsize=8.4)
        
        # Divider line
        ax2.plot([bx + 0.15, bx + step_w - 0.15], [0.96, 0.96], color="#a2d9ce", lw=0.8)
        
        # Description
        ax2.text(bx + step_w / 2.0, 0.54, desc, ha="center", va="center",
                 color="#16a085", fontsize=7.2, linespacing=1.2)
        
        # Connecting arrow
        if idx < num_steps - 1:
            arr_x = bx + step_w + 0.04
            arr_end = arr_x + gap - 0.08
            ax2.add_patch(patches.FancyArrowPatch((arr_x, 1.08), (arr_end, 1.08), arrowstyle="->",
                                                  mutation_scale=12, color="#117a65", lw=1.8))

    plt.subplots_adjust(left=0.02, right=0.98, top=0.94, bottom=0.05)
    plt.savefig("figures/fig1_architecture.png", dpi=300)
    plt.close()
    print("Figure 1 generated successfully.")


# =========================================================================
# FIGURE 2: Bottleneck Resource Geometry and Constructive PREPARE Flow
# =========================================================================
def generate_fig2():
    fig = plt.figure(figsize=(12.0, 5.5), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.20)

    ax1 = fig.add_subplot(gs[0])
    ax2 = fig.add_subplot(gs[1])

    # ---------------------------------------------------------------------
    # PANEL (a): Geometric Decomposition of Bottleneck Resource
    # ---------------------------------------------------------------------
    ax1.set_xlim(-0.5, 9.5)
    ax1.set_ylim(-0.5, 7.2)
    ax1.set_aspect("equal")
    ax1.set_title(r"(a) Geometric 5-Tuple: $r = (\mathcal{C}(r), B_{0,r}, B_{1,r}, E_{0,r}, E_{1,r})$",
                  fontsize=10.5, fontweight="bold", pad=28)

    ax1.grid(True, which="both", color="#eaecee", linestyle="-", linewidth=0.6, zorder=0)
    ax1.set_xticks(range(10))
    ax1.set_yticks(range(8))
    ax1.set_xlabel("Grid Column $x$", fontsize=9)
    ax1.set_ylabel("Grid Row $y$", fontsize=9)

    # 1. Obstacle Walls
    wall_top = patches.Rectangle((3, 4), 3, 3, fc="#566573", ec="#2c3e50", lw=1.5, hatch="//", zorder=2)
    wall_bot = patches.Rectangle((3, 0), 3, 3, fc="#566573", ec="#2c3e50", lw=1.5, hatch="//", zorder=2)
    ax1.add_patch(wall_top)
    ax1.add_patch(wall_bot)
    ax1.text(4.5, 5.5, "Obstacle Wall\n(Impassable)", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5, zorder=3)
    ax1.text(4.5, 1.5, "Obstacle Wall\n(Impassable)", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5, zorder=3)

    # 2. Exterior Staging E_0 (cols 0-1, rows 2-4)
    e0 = patches.Rectangle((0, 2), 2, 3, fc="#f4ecf7", ec="#8e44ad", lw=1.5, linestyle="--", zorder=1)
    ax1.add_patch(e0)
    ax1.text(1.0, 4.3, r"$E_{0,r}$", ha="center", va="center", color="#6c3483", fontweight="bold", fontsize=11, zorder=3)
    ax1.text(1.0, 2.7, "Exterior\nStaging 0", ha="center", va="center", color="#8e44ad", fontsize=7.5, zorder=3)

    # 3. Exterior Staging E_1 (cols 8-9, rows 2-4)
    e1 = patches.Rectangle((8, 2), 2, 3, fc="#f4ecf7", ec="#8e44ad", lw=1.5, linestyle="--", zorder=1)
    ax1.add_patch(e1)
    ax1.text(9.0, 4.3, r"$E_{1,r}$", ha="center", va="center", color="#6c3483", fontweight="bold", fontsize=11, zorder=3)
    ax1.text(9.0, 2.7, "Exterior\nStaging 1", ha="center", va="center", color="#8e44ad", fontsize=7.5, zorder=3)

    # 4. Entry Boundary B_0 (col 2, rows 2-4)
    b0 = patches.Rectangle((2, 2), 1, 3, fc="#e8f8f5", ec="#16a085", lw=1.5, zorder=1)
    ax1.add_patch(b0)
    ax1.text(2.5, 4.3, r"$B_{0,r}$", ha="center", va="center", color="#117a65", fontweight="bold", fontsize=10.5, zorder=3)
    ax1.text(2.5, 2.4, "Entry 0", ha="center", va="center", color="#16a085", fontsize=7.5, zorder=3)

    # 5. Entry Boundary B_1 (col 7, rows 2-4)
    b1 = patches.Rectangle((7, 2), 1, 3, fc="#e8f8f5", ec="#16a085", lw=1.5, zorder=1)
    ax1.add_patch(b1)
    ax1.text(7.5, 4.3, r"$B_{1,r}$", ha="center", va="center", color="#117a65", fontweight="bold", fontsize=10.5, zorder=3)
    ax1.text(7.5, 2.4, "Entry 1", ha="center", va="center", color="#16a085", fontsize=7.5, zorder=3)

    # 6. Critical Corridor Core C(r) (cols 3-5, row 3)
    corridor = patches.Rectangle((3, 3), 3, 1, fc="#fef9e7", ec="#f39c12", lw=2.0, zorder=2)
    ax1.add_patch(corridor)
    ax1.text(3.6, 3.5, r"$\mathcal{C}(r)$", ha="center", va="center", color="#b7950b", fontweight="bold", fontsize=10, zorder=3)

    # 7. Safe Cell / Pocket (col 2, row 5)
    safe_cell = patches.Rectangle((2, 5), 1, 1, fc="#d5f5e3", ec="#27ae60", lw=1.8, linestyle=":", zorder=2)
    ax1.add_patch(safe_cell)
    ax1.text(2.5, 5.5, "Safe\nPocket", ha="center", va="center", color="#1e8449", fontweight="bold", fontsize=7.5, zorder=3)

    # 8. Visual Demonstration Agents
    # Winner Agent i* staged at Boundary B_0 (at (2.5, 3.5))
    agent_win = patches.Circle((2.5, 3.5), 0.35, fc="#2980b9", ec="#1b4f72", lw=1.6, zorder=4)
    ax1.add_patch(agent_win)
    ax1.text(2.5, 3.5, r"$i^*$", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5, zorder=5)

    # Blocker Agent in corridor (at (5.2, 3.5))
    agent_block = patches.Circle((5.2, 3.5), 0.35, fc="#e74c3c", ec="#922b21", lw=1.6, zorder=4)
    ax1.add_patch(agent_block)
    ax1.text(5.2, 3.5, "$j$", ha="center", va="center", color="white", fontweight="bold", fontsize=8.5, zorder=5)

    # Yielding trajectory curved arrow from (5.0, 3.7) to (2.7, 5.3)
    arr_yield = patches.FancyArrowPatch((5.0, 3.7), (2.7, 5.3), arrowstyle="->",
                                       connectionstyle="arc3,rad=-0.22",
                                       mutation_scale=13, color="#c0392b", lw=2.0, linestyle="--", zorder=4)
    ax1.add_patch(arr_yield)
    ax1.text(3.9, 4.75, "Active Yield Path", ha="center", va="center",
             color="#922b21", fontweight="bold", fontsize=7.4, zorder=5,
             bbox=dict(boxstyle="round,pad=0.2", fc="#fdedec", ec="#e74c3c", lw=0.8))

    # Top horizontal legend banner
    leg_elements = [
        patches.Patch(facecolor="#fef9e7", edgecolor="#f39c12", label=r"$\mathcal{C}(r)$ Core"),
        patches.Patch(facecolor="#e8f8f5", edgecolor="#16a085", label=r"$B_{s,r}$ Boundary"),
        patches.Patch(facecolor="#f4ecf7", edgecolor="#8e44ad", linestyle="--", label=r"$E_{s,r}$ Staging"),
        patches.Patch(facecolor="#d5f5e3", edgecolor="#27ae60", linestyle=":", label="Safe Cell"),
        patches.Patch(facecolor="#566573", edgecolor="#2c3e50", hatch="//", label="Wall"),
    ]
    ax1.legend(handles=leg_elements, loc="lower center", bbox_to_anchor=(0.5, 1.01),
               ncol=5, fontsize=7.5, frameon=True, edgecolor="#bdc3c7")

    # ---------------------------------------------------------------------
    # PANEL (b): Constructive PREPARE Protocol Execution Sequence
    # ---------------------------------------------------------------------
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 7.2)
    ax2.axis("off")
    ax2.set_title("(b) Constructive PREPARE Protocol Execution Sequence",
                  fontsize=10.5, fontweight="bold", pad=28)

    fsm_steps = [
        ("Step 1: Contender Consensus",
         r"Contenders evaluate $(w_j(t),\, \xi_j(t))$ independently" + "\n" +
         r"Unique winner $i^* = \arg\max_{j \in \Gamma_r(t)} (w_j, \xi_j)$ (Proposition 1)",
         "#1f618d", "#ebf5fb"),

        ("Step 2: Enter PREPARE State",
         r"Winner $i^*$ transitions to $\mathrm{PREPARE}$ at boundary $B_{s,r}$" + "\n" +
         r"Non-owners held in $\mathrm{REQUEST}$; envelope entry strictly blocked",
         "#7d3c98", "#f5eef8"),

        ("Step 3: Active Blocker Yielding",
         r"Non-owner blockers commanded via $\mathrm{YIELD\_ACTION}$" + "\n" +
         r"Yield into safe staging cells within $T \leq T_{\mathrm{prepare}}^{\max}$ steps",
         "#b9770e", "#fef9e7"),

        ("Step 4: Verified Clearance & HOLD Grant",
         r"Corridor $\mathcal{C}(r)$ and exit envelope verified completely vacant" + "\n" +
         r"Winner transitions to $\mathrm{HOLD}$; grants exclusive traversal lock",
         "#229954", "#eafaf1"),

        ("Step 5: Verified Traversal & RELEASE",
         r"Agent $i^*$ executes verified exit transition $B_{1-s,r} \to E_{1-s,r}$" + "\n" +
         r"Releases lock, resets $w_{i^*} \leftarrow 0$, transitions $\mathrm{RELEASE} \to \mathrm{IDLE}$",
         "#117a65", "#e8f8f5"),
    ]

    card_w = 9.2
    card_h = 1.08
    y_positions = [5.60, 4.25, 2.90, 1.55, 0.20]

    for idx, (head_title, desc, col_primary, col_bg) in enumerate(fsm_steps):
        y = y_positions[idx]
        
        # Outer card
        ax2.add_patch(patches.FancyBboxPatch((0.4, y), card_w, card_h, boxstyle="round,pad=0.08",
                                             ec=col_primary, fc=col_bg, lw=1.5))
        
        # Full width colored header banner across the top of the card
        banner_w = card_w - 0.16
        banner_h = 0.32
        banner_x = 0.48
        banner_y = y + card_h - 0.36
        ax2.add_patch(patches.FancyBboxPatch((banner_x, banner_y), banner_w, banner_h,
                                             boxstyle="round,pad=0.04",
                                             ec=col_primary, fc=col_primary, lw=0.8))
        ax2.text(0.4 + card_w / 2.0, banner_y + banner_h / 2.0, head_title,
                 ha="center", va="center", color="white", fontweight="bold", fontsize=8.2)
        
        # Description text below banner
        ax2.text(0.4 + card_w / 2.0, y + 0.34, desc, ha="center", va="center",
                 color="#2c3e50", fontsize=7.5, linespacing=1.22)

        # Connecting arrow to next step
        if idx < len(fsm_steps) - 1:
            arr_top = y - 0.03
            arr_bot = y_positions[idx+1] + card_h + 0.03
            ax2.add_patch(patches.FancyArrowPatch((0.4 + card_w / 2.0, arr_top),
                                                  (0.4 + card_w / 2.0, arr_bot),
                                                  arrowstyle="->", mutation_scale=11,
                                                  color="#7f8c8d", lw=1.5))

    plt.subplots_adjust(left=0.04, right=0.98, top=0.88, bottom=0.06)
    plt.savefig("figures/fig2_prepare_geometry.png", dpi=300)
    plt.close()
    print("Figure 2 generated successfully.")


# =========================================================================
# FIGURE 3: Permutation Orbit Conformity & Reservation Factorial Effect
# =========================================================================
def generate_fig3():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.0), dpi=300)

    # (a) Permutation Orbit Violation Rates across 200 Orbits (4,800 runs/variant)
    variants = ["PE-PUCT\n(Ours)", "Fixed-ID\nTie-Break", "Row-Order\nControl", "ID-Perturbed\nPrior"]
    violations = [0.0, 29.5, 8.5, 33.5]
    err_low = [0.0, 29.5 - 23.3, 8.5 - 5.0, 33.5 - 27.0]
    err_high = [1.83, 36.3 - 29.5, 13.3 - 8.5, 40.5 - 33.5]
    colors = ["#27ae60", "#e74c3c", "#f39c12", "#9b59b6"]

    bars = ax1.bar(variants, violations, yerr=[err_low, err_high], capsize=4, color=colors, alpha=0.85, edgecolor="#2c3e50", lw=1.2)
    ax1.set_ylabel("Orbit Violation Rate (%)")
    ax1.set_ylim(-1, 45)
    ax1.set_title(r"(a) Permutation Robustness ($N_{\mathrm{physical}}=200$ Orbits)", fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)

    for bar, val in zip(bars, violations):
        yval = bar.get_height()
        label = f"{val:.1f}%\n(0/200)" if val == 0.0 else f"{val:.1f}%"
        ax1.text(bar.get_x() + bar.get_width()/2.0, yval + 3.5, label, ha="center", va="bottom", fontsize=8, fontweight="bold")

    # (b) Factorial Reservation Effect (Matched N=200 Physical Bottlenecks)
    k_labels = ["K = 0", "K = 1", "K = 2"]
    res_off = [0.0, 0.0, 0.0]
    res_on = [28.5, 28.5, 30.0]
    x = np.arange(len(k_labels))
    width = 0.35

    ax2.bar(x - width/2, res_off, width, label="Reservation OFF", color="#95a5a6", edgecolor="#34495e", lw=1.2)
    bars2 = ax2.bar(x + width/2, res_on, width, label="Reservation ON (ESP-DTS)", color="#2980b9", edgecolor="#1a5276", lw=1.2)
    ax2.set_ylabel("Success Rate (%)")
    ax2.set_ylim(0, 42)
    ax2.set_xticks(x)
    ax2.set_xticklabels(k_labels)
    ax2.set_title(r"(b) Factorial Reservation Feasibility ($N_{\mathrm{physical}}=200$)", fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.5)

    for bar, val in zip(bars2, res_on):
        ax2.text(bar.get_x() + bar.get_width()/2.0, val + 1.2, f"{val:.1f}%\n(+{val:.1f} pp)", ha="center", va="bottom", fontsize=8, fontweight="bold")

    plt.tight_layout()
    plt.savefig("figures/fig3_permutation_factorial.png", dpi=300)
    plt.close()
    print("Figure 3 generated successfully.")


# =========================================================================
# FIGURE 4: Density Scaling Curve Across M in {4, 8, 16, 32, 64}
# =========================================================================
def generate_fig4():
    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=300)

    m_levels = [4, 8, 16, 32, 64]
    esp_dts = [30.0, 1.0, 0.0, 0.0, 0.0]
    pibt = [82.0, 43.0, 3.0, 0.0, 0.0]
    mats_lp = [83.0, 46.0, 4.0, 0.0, 0.0]

    ax.plot(m_levels, esp_dts, marker="o", color="#2980b9", lw=2.2, markersize=6, label="ESP-DTS (Author Code)")
    ax.plot(m_levels, pibt, marker="s", color="#27ae60", lw=1.8, markersize=5, linestyle="--", label="PIBT (Verified Reimpl.)")
    ax.plot(m_levels, mats_lp, marker="^", color="#e67e22", lw=1.8, markersize=5, linestyle="-.", label="MATS-style MCTS (Heuristic Comp.)")

    ax.set_xlabel(r"Agent Population $M$ (Grid $32 \times 32$, Obstacle Density 0.15)")
    ax.set_ylabel("Success Rate (%)")
    ax.set_title(r"Density Scaling Curve Across $M \in \{4, 8, 16, 32, 64\}$ ($N_{\mathrm{physical}}=500$, 1,500 Valid Runs Total)", fontweight="bold")
    ax.set_xticks(m_levels)
    ax.set_xticklabels(["4", "8", "16", "32", "64"])
    ax.set_ylim(-2, 100)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8.5)

    ax.annotate("Reservation Overhead\n(30.0% vs 82-83%)", xy=(4, 30.0), xytext=(6.5, 55.0),
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.5),
                fontsize=8, fontweight="bold", color="#922b21")
    ax.annotate(r"$M \geq 32$: Finite-horizon infeasibility" + "\n+ dense coordination failures", xy=(32, 0.0), xytext=(22, 22.0),
                arrowprops=dict(arrowstyle="->", color="#7f8c8d", lw=1.5),
                fontsize=8, fontweight="bold", color="#34495e")

    plt.tight_layout()
    plt.savefig("figures/fig4_scaling_frontier.png", dpi=300)
    plt.close()
    print("Figure 4 generated successfully.")


if __name__ == "__main__":
    generate_fig1()
    generate_fig2()
    generate_fig3()
    generate_fig4()
    print("All 4 figures successfully generated in figures/ directory.")
