"""NovaCharge monthly shipment LP (Exhibit 1), solved with PuLP + CBC."""
import pulp

plants = {"Pune": 8000, "Chennai": 6000}
demand = {"North": 5000, "South": 4000, "East": 3000}
cost = {("Pune", "North"): 420, ("Pune", "South"): 380,
        ("Pune", "East"): 560, ("Chennai", "North"): 610,
        ("Chennai", "South"): 150, ("Chennai", "East"): 390}


def solve(chennai_cap):
    cap = dict(plants, Chennai=chennai_cap)
    m = pulp.LpProblem("shipments", pulp.LpMinimize)
    x = {k: pulp.LpVariable(f"x_{k[0]}_{k[1]}", lowBound=0)
         for k in cost}
    # objective: total shipping cost
    m += pulp.lpSum(cost[k] * x[k] for k in cost)
    # plant capacity
    for p in cap:
        m += (pulp.lpSum(x[p, r] for r in demand) <= cap[p],
              f"cap_{p}")
    # meet regional demand
    for r in demand:
        m += (pulp.lpSum(x[p, r] for p in cap) == demand[r],
              f"dem_{r}")
    m.solve(pulp.PULP_CBC_CMD(msg=0))
    print(f"\nChennai capacity {chennai_cap:,}: "
          f"{pulp.LpStatus[m.status]}, "
          f"cost Rs {pulp.value(m.objective):,.0f}")
    for k in cost:
        if x[k].value() > 0:
            print(f"  {k[0]:>7} -> {k[1]:<5} "
                  f"{x[k].value():>6,.0f} packs @ Rs {cost[k]}")
    for n, c in m.constraints.items():
        print(f"  shadow price {n:<12} {c.pi:>7.1f}")
    # validation: demand met, capacity respected
    for r in demand:
        assert abs(sum(x[p, r].value() for p in cap) - demand[r]) < 1e-6
    for p in cap:
        assert sum(x[p, r].value() for r in demand) <= cap[p] + 1e-6
    print("  validation: demand and capacity checks passed")


solve(6000)   # base case
solve(4000)   # sensitivity: Chennai capacity falls to 4,000
