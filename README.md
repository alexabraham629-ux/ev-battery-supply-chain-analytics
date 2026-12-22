# NovaCharge Energy: supply chain analytics for an EV battery maker

A case study on fixing the supply chain of a Pune-based maker of electric two-wheeler batteries. It covers shipment planning, supplier risk, safety stock, warehouse choice and delivery routing, and ends in a 90-day action plan for the CEO.

![Optimal shipment plans](images/shipment_plan.png)

## Business challenge

NovaCharge (a teaching case with ₹1,850 crore revenue) holds 78 days of stock and still runs out 11% of the time. Gross margin fell from 21% to 17% in two years. A port jam and a graphite licensing change stopped the Chennai plant for nine days and cost ₹60 crore in sales.

## Method

- Linear programme for monthly plant-to-region shipments (Python, PuLP with CBC), with shadow prices and capacity sensitivity
- Supplier scorecard and Kraljic segmentation
- Safety stock by supplier route at a 98% service level, including lead-time variability
- Weighted scoring of three warehouse sites under four sets of weights
- Delivery routing with nearest neighbour and 2-opt, checked against the exact optimum
- Risk scoring and an indicative business case

## Key findings

- **Shipments:** the lowest-cost plan is ₹40.4 lakh a month. If Chennai's capacity drops from 6,000 to 4,000 packs, cost rises only ₹3.4 lakh, but no spare capacity is left. Fragility is the bigger problem.
- **Suppliers:** the largest cell supplier delivers on time only 73% of the time and needs 15.7 days of safety stock, against 2.0 for the Indian supplier. A rebalanced mix cuts cell safety stock by 21% for about ₹21 crore a year.
- **Warehouse:** Hyderabad is the best fourth site unless cost carries more than 40% of the decision weight.
- **Routing:** one planned route covers ten dealer stops in 514 km, against 1,067 km for separate trips. It matches the exact optimum.
- **Cash:** hitting the inventory and receivables targets would release about ₹129 crore of working capital.

![Warehouse choice by cost weight](images/warehouse_sensitivity.png)

![Dealer route from the Delhi warehouse](images/delivery_route.png)

## Recommendation

Fix information first with joint planning and a control tower. Then cut the Chinese share of cells from 65% to 50%, hedge dollar payables, open the Hyderabad hub and phase in new technology only as each stage shows results.

## Limitations

The LP covers one month and ignores seasonality. The dealer stops are illustrative and the rupee benefits are indicative. All assumptions are in section 8 of the report.

## Repository structure

```
├── NovaCharge_Analysis.ipynb   # Full analysis, step by step, with outputs
├── nova_analysis.py            # The same analysis as one script
├── lp_shipments.py             # Short standalone version of the shipment LP
├── data/                       # Cached road distances for the dealer stops
├── outputs/                    # Result tables
├── reports/                    # Full report (20 pages) and 15-slide deck for the CEO
└── images/                     # Charts from the report
```

## How to run

```
pip install -r requirements.txt
python nova_analysis.py
```

Run from the repository root. A clean re-run reproduces the results above. Assumptions are marked `[A]` in the code. PuLP is pinned to 2.9.0.

## Tech stack

Python · PuLP (CBC) · OSRM

MBA coursework in Supply Chain Analytics, CHRIST (Deemed to be University), December 2026.
