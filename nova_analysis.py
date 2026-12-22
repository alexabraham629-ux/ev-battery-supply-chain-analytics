"""
NovaCharge Energy end-term case: analysis (MBA542B Supply Chain Analytics).
All inputs come from the case exhibits unless marked [A] (assumption).
Run:  python nova_analysis.py   -> outputs/*.csv and *.png
"""
import json
import math
import os
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pulp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs"); os.makedirs(OUT, exist_ok=True)
DATA = os.path.join(HERE, "data"); os.makedirs(DATA, exist_ok=True)
C = ["#1f4e79", "#c55a11", "#548235", "#7f6000", "#7030a0", "#808080"]


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)


def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(OUT, name), dpi=200); plt.close(fig)


# =============================================================================
# 0. Case facts and derived numbers
# =============================================================================
REVENUE = 1850                      # Rs crore, FY2026
GM_NOW, GM_BEFORE = 0.17, 0.21
DIO, DSO, DPO = 78, 71, 45
FACTS = {
    "Cash-to-cash cycle (days)": DIO + DSO - DPO,
    "Gross-margin erosion (Rs crore/yr)": round((GM_BEFORE - GM_NOW) * REVENUE, 1),
    "Outbound transport (Rs crore/yr)": round(0.09 * REVENUE, 1),
    "Lost sales from 9-day stoppage (Rs crore)": 60,
    "Lost sales as % of revenue": round(60 / REVENUE * 100, 1),
    "Working capital tied in receivables (Rs crore)": round(REVENUE * DSO / 365, 0),
}

# =============================================================================
# 1. Task 3: transportation LP (Exhibit 1)
# =============================================================================
PLANTS = {"Pune": 8000, "Chennai": 6000}
DEMAND = {"North (Delhi)": 5000, "South (Chennai)": 4000, "East (Kolkata)": 3000}
COST = {("Pune", "North (Delhi)"): 420, ("Pune", "South (Chennai)"): 380, ("Pune", "East (Kolkata)"): 560,
        ("Chennai", "North (Delhi)"): 610, ("Chennai", "South (Chennai)"): 150, ("Chennai", "East (Kolkata)"): 390}


def solve_lp(cap):
    m = pulp.LpProblem("NovaCharge_shipments", pulp.LpMinimize)
    x = {k: pulp.LpVariable(f"x_{k[0]}_{k[1].split()[0]}", lowBound=0) for k in COST}
    m += pulp.lpSum(COST[k] * x[k] for k in COST)
    for p, c in cap.items():
        m += (pulp.lpSum(x[(p, r)] for r in DEMAND) <= c, f"cap_{p}")
    for r, d in DEMAND.items():
        m += (pulp.lpSum(x[(p, r)] for p in cap) == d, f"dem_{r.split()[0]}")
    st = m.solve(pulp.PULP_CBC_CMD(msg=0))
    status = pulp.LpStatus[st]
    if status != "Optimal":
        return status, None, None, None
    flows = {k: x[k].value() for k in COST}
    duals = {n: c.pi for n, c in m.constraints.items()}
    slack = {n: c.slack for n, c in m.constraints.items()}
    return status, pulp.value(m.objective), flows, (duals, slack)


def lp_table(flows):
    rows = []
    for p in PLANTS:
        rows.append([p] + [round(flows[(p, r)]) for r in DEMAND] + [round(sum(flows[(p, r)] for r in DEMAND))])
    return pd.DataFrame(rows, columns=["Plant"] + list(DEMAND) + ["Total shipped"])


base_status, base_cost, base_flows, (base_duals, base_slack) = solve_lp(PLANTS)
red_status, red_cost, red_flows, (red_duals, red_slack) = solve_lp({"Pune": 8000, "Chennai": 4000})
lp_table(base_flows).to_csv(os.path.join(OUT, "lp_base.csv"), index=False)
lp_table(red_flows).to_csv(os.path.join(OUT, "lp_chennai4000.csv"), index=False)

# capacity sweep for Chennai (sensitivity)
sweep = []
for cap in range(3000, 8001, 250):
    stt, cst, fl, _ = solve_lp({"Pune": 8000, "Chennai": cap})
    sweep.append(dict(chennai_cap=cap, status=stt, cost=cst))
sweep = pd.DataFrame(sweep); sweep.to_csv(os.path.join(OUT, "lp_sweep.csv"), index=False)

# a naive manual plan for comparison [A]: each plant serves its nearest-cost region first,
# then splits the East evenly
naive = {("Pune", "North (Delhi)"): 5000, ("Pune", "South (Chennai)"): 0, ("Pune", "East (Kolkata)"): 1500,
         ("Chennai", "North (Delhi)"): 0, ("Chennai", "South (Chennai)"): 4000, ("Chennai", "East (Kolkata)"): 1500}
naive_cost = sum(COST[k] * v for k, v in naive.items())

LP = dict(base_cost=base_cost, red_cost=red_cost, naive_cost=naive_cost,
          base_duals={k: round(v, 1) for k, v in base_duals.items()},
          base_slack={k: round(v, 1) for k, v in base_slack.items()},
          red_duals={k: round(v, 1) for k, v in red_duals.items()})
json.dump(LP, open(os.path.join(OUT, "lp_summary.json"), "w"), indent=1)

# =============================================================================
# 2. Task 3: fourth-warehouse evaluation (Exhibit 2), weighted factor rating
# =============================================================================
SITES = pd.DataFrame({"Site": ["Nagpur", "Hyderabad", "Kolkata"], "Fixed cost (Rs cr/yr)": [4.2, 5.0, 3.6],
                      "Delivery time (days)": [2.1, 1.6, 2.8], "Carbon index": [100, 90, 120]}).set_index("Site")


def norm(col):  # lower is better -> 0..1, 1 = best
    return (col.max() - col) / (col.max() - col.min())


N = pd.DataFrame({"cost": norm(SITES["Fixed cost (Rs cr/yr)"]), "resp": norm(SITES["Delivery time (days)"]),
                  "green": norm(SITES["Carbon index"])})
WEIGHT_SETS = {"Cost-led (50/25/25)": (0.5, 0.25, 0.25), "Balanced (34/33/33)": (1 / 3, 1 / 3, 1 / 3),
               "Board priorities (30/35/35)": (0.30, 0.35, 0.35), "Green-led (25/25/50)": (0.25, 0.25, 0.5)}
ws_rows = []
for name, (a, b, c_) in WEIGHT_SETS.items():
    sc = a * N.cost + b * N.resp + c_ * N.green
    ws_rows.append({"Weights (cost/speed/carbon)": name, **{s: round(sc[s], 3) for s in SITES.index}, "Winner": sc.idxmax()})
WS = pd.DataFrame(ws_rows); WS.to_csv(os.path.join(OUT, "warehouse_scores.csv"), index=False)
N.round(3).to_csv(os.path.join(OUT, "warehouse_normalised.csv"))
# break-even cost weight: Nagpur vs Hyderabad with speed and carbon sharing the rest equally
grid = []
for wc in [i / 100 for i in range(0, 101, 2)]:
    rest = (1 - wc) / 2
    sc = wc * N.cost + rest * N.resp + rest * N.green
    grid.append(dict(cost_weight=wc, **{s: sc[s] for s in SITES.index}))
grid = pd.DataFrame(grid)
be = grid[grid.Nagpur >= grid.Hyderabad].cost_weight.min()
WH = dict(breakeven_cost_weight=float(be))

# =============================================================================
# 3. Task 2: cell-supplier scorecard and sourcing mix (Exhibit 3)
# =============================================================================
SUP = pd.DataFrame({"Supplier": ["K", "C1", "C2", "I"], "Country": ["South Korea", "China", "China", "India"],
                    "Share": [0.25, 0.40, 0.25, 0.10], "Cost index": [115, 100, 98, 125],
                    "OTIF": [0.96, 0.73, 0.85, 0.90], "Lead time": [21, 28, 30, 7],
                    "Geo risk": [2, 5, 5, 1]}).set_index("Supplier")   # [A] 1 low - 5 high (route + licensing exposure)
W = {"Cost index": 0.30, "OTIF": 0.35, "Lead time": 0.15, "Geo risk": 0.20}   # [A]
rate = pd.DataFrame({
    "Cost index": 1 + 4 * (SUP["Cost index"].max() - SUP["Cost index"]) / (SUP["Cost index"].max() - SUP["Cost index"].min()),
    "OTIF": 1 + 4 * (SUP.OTIF - SUP.OTIF.min()) / (SUP.OTIF.max() - SUP.OTIF.min()),
    "Lead time": 1 + 4 * (SUP["Lead time"].max() - SUP["Lead time"]) / (SUP["Lead time"].max() - SUP["Lead time"].min()),
    "Geo risk": 6 - SUP["Geo risk"]})
SUP["Score"] = sum(W[k] * rate[k] for k in W)
SUP.round(2).to_csv(os.path.join(OUT, "supplier_scorecard.csv"))


def mix_metrics(shares):
    s = pd.Series(shares)
    return dict(cost=float((s * SUP["Cost index"]).sum()), otif=float((s * SUP.OTIF).sum()),
                lead=float((s * SUP["Lead time"]).sum()), china=float(s["C1"] + s["C2"]))


MIXES = {"Current": {"K": .25, "C1": .40, "C2": .25, "I": .10},
         "Proposed (hedge)": {"K": .30, "C1": .25, "C2": .25, "I": .20}}
MIX = pd.DataFrame({k: mix_metrics(v) for k, v in MIXES.items()}).T
MIX.round(3).to_csv(os.path.join(OUT, "sourcing_mix.csv"))
# [A] cells ~45% of COGS; COGS = 83% of revenue
CELL_SPEND = 0.45 * (1 - GM_NOW) * REVENUE
mix_premium = (MIX.loc["Proposed (hedge)", "cost"] / MIX.loc["Current", "cost"] - 1) * CELL_SPEND
# [A] imports ~ 55% of COGS, 80% dollar-priced and unhedged
FX_EXPOSED = 0.55 * (1 - GM_NOW) * REVENUE * 0.80
FX = dict(cell_spend=CELL_SPEND, mix_premium=mix_premium, fx_exposed=FX_EXPOSED, fx_hit_6pc=0.06 * FX_EXPOSED)

# casing quality: DPMO -> sigma (1.5 shift)
from statistics import NormalDist
sigma = lambda dpmo: NormalDist().inv_cdf(1 - dpmo / 1e6) + 1.5
QUAL = dict(sigma_now=round(sigma(4200), 2), sigma_target=round(sigma(1000), 2))

# =============================================================================
# 4. Task 3: delivery-routing heuristic (illustrative Delhi-NCR dealer run) [A]
# =============================================================================
STOPS = {"Delhi WH": (77.10, 28.62), "Gurugram": (77.03, 28.46), "Noida": (77.39, 28.54), "Faridabad": (77.32, 28.41),
         "Ghaziabad": (77.44, 28.67), "Meerut": (77.71, 28.98), "Sonipat": (77.02, 28.99), "Panipat": (76.97, 29.39),
         "Rohtak": (76.61, 28.90), "Rewari": (76.62, 28.20)}
names = list(STOPS)
f = os.path.join(DATA, "osrm_ncr.json")
if not os.path.exists(f):
    url = ("https://router.project-osrm.org/table/v1/driving/" + ";".join(f"{a},{b}" for a, b in STOPS.values())
           + "?annotations=distance")
    req = urllib.request.Request(url, headers={"User-Agent": "student-supply-chain-model"})
    json.dump(json.load(urllib.request.urlopen(req, timeout=60)), open(f, "w"))
D = json.load(open(f))["distances"]
dist = lambda i, j: D[i][j] / 1000


def tour_len(t):
    return sum(dist(t[k], t[k + 1]) for k in range(len(t) - 1))


def nearest_neighbour():
    t, left = [0], set(range(1, len(names)))
    while left:
        nxt = min(left, key=lambda j: dist(t[-1], j)); t.append(nxt); left.remove(nxt)
    return t + [0]


def two_opt(t):
    best, improved = t[:], True
    while improved:
        improved = False
        for i in range(1, len(best) - 2):
            for k in range(i + 1, len(best) - 1):
                cand = best[:i] + best[i:k + 1][::-1] + best[k + 1:]
                if tour_len(cand) < tour_len(best) - 1e-9:
                    best, improved = cand, True
    return best


# exact TSP (MTZ) to measure the heuristic gap
def exact_tsp():
    n = len(names); m = pulp.LpProblem("tsp", pulp.LpMinimize)
    x = {(i, j): pulp.LpVariable(f"x{i}_{j}", cat="Binary") for i in range(n) for j in range(n) if i != j}
    u = {i: pulp.LpVariable(f"u{i}", 1, n - 1) for i in range(1, n)}
    m += pulp.lpSum(dist(i, j) * v for (i, j), v in x.items())
    for i in range(n):
        m += pulp.lpSum(x[i, j] for j in range(n) if j != i) == 1
        m += pulp.lpSum(x[j, i] for j in range(n) if j != i) == 1
    for i in range(1, n):
        for j in range(1, n):
            if i != j: m += u[i] - u[j] + (n - 1) * x[i, j] <= n - 2
    m.solve(pulp.PULP_CBC_CMD(msg=0, timeLimit=120))
    t, cur = [0], 0
    while True:
        cur = next(j for j in range(n) if j != cur and x[cur, j].value() > 0.5)
        t.append(cur)
        if cur == 0: break
    return t


nn = nearest_neighbour(); opt2 = two_opt(nn); ex = exact_tsp()
ROUTE = dict(nn_km=tour_len(nn), opt2_km=tour_len(opt2), exact_km=tour_len(ex),
             nn=[names[i] for i in nn], opt2=[names[i] for i in opt2])
# naive "hub and spoke" (one out-and-back trip per stop) for comparison
ROUTE["spoke_km"] = sum(2 * dist(0, j) for j in range(1, len(names)))
json.dump(ROUTE, open(os.path.join(OUT, "route_summary.json"), "w"), indent=1)

# =============================================================================
# 5. Charts and diagrams
# =============================================================================
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def fig_flows():
    stages = ["Cell / graphite /\nchip suppliers", "Ports &\ncustoms", "Pune & Chennai\nplants", "Pune, Chennai,\nDelhi WHs", "OEMs, dealers,\nexports"]
    lanes = [("Material", "#1f4e79", "r", "Problem: 65% of cells on one 28-day route; 78 days stock yet 11% stockouts"),
             ("Money", "#548235", "l", "Problem: dealers pay in 71 days, suppliers paid in 45; cash-to-cash 104 days; 80% of imports unhedged"),
             ("Information", "#c55a11", "b", "Problem: data split across ERP, portals, spreadsheets; OEM changes reach suppliers late; MAPE 34%"),
             ("Ownership", "#7030a0", "r", "Problem: consignment-stock disputes with OEMs; no battery passport or proof of cell origin")]
    fig, ax = plt.subplots(figsize=(10, 5.8)); ax.set_xlim(0, 16); ax.set_ylim(0, 8.6); ax.axis("off")
    xs = [2.6 + i * 3.0 for i in range(len(stages))]
    for x, s in zip(xs, stages):
        ax.add_patch(FancyBboxPatch((x - 1.1, 7.1), 2.2, 1.1, boxstyle="round,pad=0.02,rounding_size=0.08", fc="#dbe5f1", ec="#1f4e79"))
        ax.text(x, 7.65, s, ha="center", va="center", fontsize=10, fontweight="bold")
    for k, (nm, col, d, note) in enumerate(lanes):
        y = 5.9 - k * 1.65
        ax.add_patch(plt.Rectangle((0.15, y - 0.72), 15.7, 1.42, color=col, alpha=0.08))
        ax.text(0.3, y + 0.32, nm, fontsize=12, fontweight="bold", color=col)
        for i in range(len(xs) - 1):
            a, b = xs[i] + 0.2, xs[i + 1] - 0.2
            if d == "l": a, b = b, a
            ax.add_patch(FancyArrowPatch((a, y), (b, y), arrowstyle="<|-|>" if d == "b" else "-|>", mutation_scale=13, color=col, lw=2))
        for x in xs: ax.plot(x, y, "o", color="white", mec=col, ms=7, zorder=3)
        ax.text(8.2, y - 0.5, note, ha="center", fontsize=9.2, style="italic", color="#333333")
    save(fig, "fig1_four_flows.png")


def fig_lp():
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    pos = {"Pune": (0.15, 0.7), "Chennai": (0.15, 0.25), "North (Delhi)": (0.85, 0.85), "South (Chennai)": (0.85, 0.5), "East (Kolkata)": (0.85, 0.15)}
    for ax, fl, cap, title in [(axes[0], base_flows, 6000, f"Base plan: Rs {base_cost/1e5:.1f} lakh/month"),
                               (axes[1], red_flows, 4000, f"Chennai at 4,000: Rs {red_cost/1e5:.1f} lakh/month")]:
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        for (p, r), v in fl.items():
            if v > 0.5:
                (x1, y1), (x2, y2) = pos[p], pos[r]
                ax.annotate("", xy=(x2 - 0.1, y2), xytext=(x1 + 0.1, y1),
                            arrowprops=dict(arrowstyle="-|>", lw=1 + v / 1000, color=C[0] if p == "Pune" else C[1]))
                ax.text(x1 + 0.1 + (x2 - x1 - 0.2) * 0.3, y1 + (y2 - y1) * 0.3 + 0.03, f"{v:,.0f} @Rs{COST[(p, r)]}", fontsize=10, ha="center",
                        bbox=dict(fc="white", ec="none", alpha=0.85))
        for n, (x, y) in pos.items():
            lab = n if n not in PLANTS else f"{n}\ncap {8000 if n == 'Pune' else cap:,}"
            ax.text(x, y, lab, ha="center", va="center", fontsize=10, fontweight="bold",
                    bbox=dict(boxstyle="round", fc="#dbe5f1" if n in PLANTS else "#fbe5d6", ec="#404040"))
        style(ax, title)
    save(fig, "fig2_lp_flows.png")

    fig, ax = plt.subplots(figsize=(7, 3.6))
    ok = sweep[sweep.status == "Optimal"]
    ax.plot(ok.chennai_cap, ok.cost / 1e5, "o-", color=C[1])
    ax.axvline(4000, ls="--", color="grey", lw=0.8); ax.text(4050, ok.cost.max() / 1e5 * 0.995, "4,000: capacity = demand", fontsize=8)
    ax.axvspan(3000, 3999, color="#c00000", alpha=0.08); ax.text(3050, ok.cost.min() / 1e5, "infeasible:\ndemand cannot\nbe met", fontsize=8, color="#c00000")
    ax.set_xlabel("Chennai monthly capacity (packs)"); ax.set_ylabel("Minimum shipping cost (Rs lakh/month)"); ax.grid(alpha=0.3)
    style(ax, "Sensitivity of shipping cost to Chennai capacity")
    save(fig, "fig3_lp_sensitivity.png")


def fig_wh():
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for s, col in zip(SITES.index, C):
        ax.plot(grid.cost_weight * 100, grid[s], color=col, lw=2, label=s)
    ax.axvline(be * 100, ls="--", color="grey", lw=0.8)
    ax.text(be * 100 + 1, 0.95, f"Nagpur overtakes Hyderabad\nwhen cost weight > {be:.0%}", fontsize=8)
    ax.set_xlabel("Weight on fixed cost (%); speed and carbon share the rest equally"); ax.set_ylabel("Weighted score (0-1)")
    ax.legend(frameon=False, fontsize=8); ax.grid(alpha=0.3)
    style(ax, "Fourth-warehouse choice: sensitivity to the cost weight")
    save(fig, "fig4_warehouse_sensitivity.png")


def fig_sup():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    s = SUP.sort_values("Score")
    axes[0].barh(s.index + " (" + s.Country + ")", s.Score, color=[C[1] if c == "China" else C[0] for c in s.Country])
    for i, v in enumerate(s.Score): axes[0].text(v + 0.05, i, f"{v:.2f}", va="center", fontsize=8)
    axes[0].set_xlim(0, 5.2); axes[0].set_xlabel("Weighted score (1-5)"); style(axes[0], "Cell-supplier scorecard")
    labels = ["Cost index", "OTIF (%)", "Lead time (days)", "China share (%)"]
    cur = [MIX.loc["Current", "cost"], MIX.loc["Current", "otif"] * 100, MIX.loc["Current", "lead"], MIX.loc["Current", "china"] * 100]
    pro = [MIX.loc["Proposed (hedge)", "cost"], MIX.loc["Proposed (hedge)", "otif"] * 100, MIX.loc["Proposed (hedge)", "lead"], MIX.loc["Proposed (hedge)", "china"] * 100]
    xs = range(len(labels)); w = 0.38
    axes[1].bar([i - w / 2 for i in xs], cur, w, color=C[5], label="Current mix")
    axes[1].bar([i + w / 2 for i in xs], pro, w, color=C[2], label="Proposed mix")
    for i in xs:
        axes[1].text(i - w / 2, cur[i] + 1, f"{cur[i]:.0f}", ha="center", fontsize=7.5)
        axes[1].text(i + w / 2, pro[i] + 1, f"{pro[i]:.0f}", ha="center", fontsize=7.5)
    axes[1].set_xticks(list(xs)); axes[1].set_xticklabels(labels, fontsize=8); axes[1].legend(frameon=False, fontsize=8)
    style(axes[1], "Current vs proposed cell sourcing mix")
    save(fig, "fig5_suppliers.png")


def fig_route():
    fig, ax = plt.subplots(figsize=(6, 5))
    for t, col, lab, ls in [(nn, C[5], f"Nearest neighbour: {ROUTE['nn_km']:.0f} km", "--"),
                            (opt2, C[0], f"NN + 2-opt: {ROUTE['opt2_km']:.0f} km", "-")]:
        ax.plot([STOPS[names[i]][0] for i in t], [STOPS[names[i]][1] for i in t], ls, color=col, lw=2, label=lab)
    for n, (x, y) in STOPS.items():
        ax.plot(x, y, "s" if n == "Delhi WH" else "o", color="black" if n == "Delhi WH" else "white", mec="black", ms=8, zorder=3)
        ax.text(x + 0.02, y + 0.02, n, fontsize=8)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude"); ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(alpha=0.2); style(ax, "Dealer delivery route from the Delhi warehouse")
    save(fig, "fig6_route.png")


def fig_roadmap():
    fig, ax = plt.subplots(figsize=(10, 4.6)); ax.set_xlim(0, 18); ax.set_ylim(0, 6.2); ax.axis("off")
    phases = [("Phase 1: See (0-6 months)", 0.2, "#1f4e79",
               ["Barcodes + RFID on|pallets and lots", "IoT trackers on|import containers", "Control tower v1:|one live dashboard", "AI forecasting for|aftermarket demand"]),
              ("Phase 2: Trust (6-12 months)", 6.1, "#c55a11",
               ["Blockchain battery|passport (EU orders)", "Serialised QR|anti-counterfeit", "OEM real-time|order tracking", "IoT temperature and|shock in all warehouses"]),
              ("Phase 3: Simulate (12-18 m)", 12.0, "#548235",
               ["Digital twin of plants,|routes and suppliers", "Scenario tests: port,|FX, capacity loss", "AI routing with|backhauls", "Prescriptive alerts|in the control tower"])]
    for t, x, col, items in phases:
        ax.add_patch(FancyBboxPatch((x, 4.8), 5.6, 0.9, boxstyle="round,pad=0.02,rounding_size=0.1", fc=col, ec=col))
        ax.text(x + 2.8, 5.25, t, ha="center", va="center", color="white", fontsize=11, fontweight="bold")
        ax.add_patch(FancyBboxPatch((x, 0.5), 5.6, 4.05, boxstyle="round,pad=0.02,rounding_size=0.1", fc="white", ec=col))
        for i, it in enumerate(items):
            ax.text(x + 0.3, 4.0 - i * 0.95, it.replace("|", chr(10)), fontsize=10, va="center", linespacing=1.15)
    for x in (5.85, 11.75):
        ax.add_patch(FancyArrowPatch((x, 5.25), (x + 0.2, 5.25), arrowstyle="-|>", mutation_scale=15, color="#404040"))
    save(fig, "fig7_tech_roadmap.png")


fig_flows(); fig_lp(); fig_wh(); fig_sup(); fig_route(); fig_roadmap()

if __name__ == "__main__":
    print("FACTS", FACTS)
    print("LP base", base_cost, "red", red_cost, "naive", naive_cost); print(lp_table(base_flows)); print(lp_table(red_flows))
    print("duals base", LP["base_duals"], "slack", LP["base_slack"]); print("duals red", LP["red_duals"])
    print(WS); print("breakeven cost weight", be)
    print(SUP.round(2)); print(MIX.round(3)); print({k: round(v, 1) for k, v in FX.items()}); print(QUAL)
    print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in ROUTE.items()})


# =============================================================================
# 6. Safety stock by cell-supplier route (Unit 2: SS = z * sqrt(L*sd^2 + d^2*sL^2))
# =============================================================================
DAILY = 12000 / 30            # packs per day (Exhibit 1 demand)
SD_DAILY = 0.25 * DAILY       # [A] daily demand std dev = 25% of mean
Z = 2.05                      # [A] 98% cycle service level
ss_rows = []
for s_, r in SUP.iterrows():
    L = r["Lead time"]
    sL = L * (1 - r.OTIF)     # [A] lead-time std dev grows with unreliability
    ss = Z * math.sqrt(L * SD_DAILY ** 2 + DAILY ** 2 * sL ** 2)
    ss_rows.append(dict(Supplier=s_, Country=r.Country, lead=L, otif=r.OTIF, sL=sL, ss_packs=ss, ss_days=ss / DAILY))
SS = pd.DataFrame(ss_rows).set_index("Supplier")
for mixname, shares in MIXES.items():
    SS.loc[mixname] = ["", (pd.Series(shares) * SS.lead).sum(), (pd.Series(shares) * SS.otif).sum(), "",
                       (pd.Series(shares) * SS.ss_packs.iloc[:4]).sum(), (pd.Series(shares) * SS.ss_days.iloc[:4]).sum()]
SS.to_csv(os.path.join(OUT, "safety_stock.csv"))


# =============================================================================
# 7. Global risk heat map (Task 4) [A] likelihood/impact scored from case evidence
# =============================================================================
RISKS = [("R1", "Single-route cell supply (Shanghai)", 4, 5), ("R2", "Rupee depreciation on unhedged imports", 4, 4),
         ("R3", "Chinese graphite export licensing", 3, 5), ("R4", "Counterfeit cells in aftermarket", 3, 4),
         ("R5", "EU battery-passport non-compliance", 3, 4), ("R6", "Casing quality / test bottleneck", 4, 3),
         ("R7", "Cyber attack on ERP / supplier portals", 2, 4), ("R8", "Cargo theft or damage in transit", 2, 3)]
RK = pd.DataFrame(RISKS, columns=["id", "risk", "likelihood", "impact"]).assign(score=lambda d: d.likelihood * d.impact)
RK.to_csv(os.path.join(OUT, "global_risks.csv"), index=False)


def fig_heat():
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for li in range(1, 6):
        for im in range(1, 6):
            s_ = li * im
            ax.add_patch(plt.Rectangle((im - 0.5, li - 0.5), 1, 1, alpha=0.45,
                                       color="#c00000" if s_ >= 15 else "#ed7d31" if s_ >= 10 else "#ffd966" if s_ >= 5 else "#a9d18e"))
    placed = {}
    for _, r in RK.iterrows():
        k = (r.impact, r.likelihood); n = placed.get(k, 0); placed[k] = n + 1
        ax.text(r.impact - 0.38 + n * 0.32, r.likelihood + 0.15, r.id, fontsize=10, fontweight="bold")
    ax.set_xlim(0.5, 5.5); ax.set_ylim(0.5, 5.5); ax.set_xticks(range(1, 6)); ax.set_yticks(range(1, 6))
    ax.set_xlabel("Impact (1-5)"); ax.set_ylabel("Likelihood (1-5)")
    style(ax, "Global risk heat map (likelihood x impact)")
    save(fig, "fig8_risk_heatmap.png")


fig_heat()
if __name__ == "__main__":
    print(SS.round(2)); print(RK)
