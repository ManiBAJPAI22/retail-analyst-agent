"""Held-out questions: written after the dev set's failures were studied, never tuned on.

The 50 dev questions (eval/build_questions.py) were used to find and fix
failures, so accuracy on them overstates how well the fixes generalise
(docs/challenges.md, C12). These questions measure that. They were written
and committed before any agent was run on them, and the rule for this file is
that no change to the agents may be made by looking at their results here.

How they differ from the dev set, on purpose:

* channels and tables the dev set barely touches: catalog and web sales and
  returns, inventory, warehouses, customer demographics, billing addresses;
* everyday wording instead of the dev set's hints: "revenue" without
  "(net paid)", "returns" without "return records", "units", "orders";
* review questions only on classes the dev set never asks about.

Same format and the same build as the dev set: gold answers come from these
queries and rules, run against the data. Build with
`uv run python -m eval.build_questions --set heldout`.
"""

from __future__ import annotations

from typing import Any

CS = ("catalog_sales JOIN date_dim ON cs_sold_date_sk = d_date_sk "
      "JOIN item ON cs_item_sk = i_item_sk")
WS = "web_sales JOIN date_dim ON ws_sold_date_sk = d_date_sk JOIN item ON ws_item_sk = i_item_sk"
SS = ("store_sales JOIN date_dim ON ss_sold_date_sk = d_date_sk "
      "JOIN item ON ss_item_sk = i_item_sk")
CR = ("catalog_returns JOIN date_dim ON cr_returned_date_sk = d_date_sk "
      "JOIN item ON cr_item_sk = i_item_sk")
WR = ("web_returns JOIN date_dim ON wr_returned_date_sk = d_date_sk "
      "JOIN item ON wr_item_sk = i_item_sk")
SR = ("store_returns JOIN date_dim ON sr_returned_date_sk = d_date_sk "
      "JOIN item ON sr_item_sk = i_item_sk")

W = "warehouse"
R = "reviews"
B = "both"

QUESTIONS: list[dict[str, Any]] = [
    # ---------------------------------------------------------------- warehouse
    {"id": "H01", "group": W, "question": "How many units were sold through the catalog in 2001?",
     "gold_sql": f"SELECT sum(cs_quantity) AS units FROM {CS} WHERE d_year = 2001",
     "answer_keys": ["units"]},
    {"id": "H02", "group": W, "question": "What was our web revenue in 2002?",
     "gold_sql": f"SELECT round(sum(ws_net_paid), 2) AS revenue FROM {WS} WHERE d_year = 2002",
     "answer_keys": ["revenue"]},
    {"id": "H03", "group": W, "question": "Which month of 2000 brought in the most catalog revenue?",
     "gold_sql": f"SELECT d_moy AS month, round(sum(cs_net_paid), 2) AS revenue FROM {CS} "
                 "WHERE d_year = 2000 GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 1, "rank_by": "revenue", "answer_keys": ["month"], "alias_kind": "month"},
    {"id": "H04", "group": W, "question": "Which 3 product categories sold the most units on the website in 2001?",
     "gold_sql": f"SELECT i_category, sum(ws_quantity) AS units FROM {WS} "
                 "WHERE d_year = 2001 AND i_category IS NOT NULL GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 3, "rank_by": "units", "ordered": True, "answer_keys": ["i_category"]},
    {"id": "H05", "group": W, "question": "How many web orders were placed in 2002?",
     "gold_sql": "SELECT count(DISTINCT ws_order_number) AS orders FROM web_sales "
                 "JOIN date_dim ON ws_sold_date_sk = d_date_sk WHERE d_year = 2002",
     "answer_keys": ["orders"]},
    {"id": "H06", "group": W, "question": "How many catalog returns did we have in 2000?",
     "gold_sql": "SELECT count(*) AS returns FROM catalog_returns "
                 "JOIN date_dim ON cr_returned_date_sk = d_date_sk WHERE d_year = 2000",
     "answer_keys": ["returns"]},
    {"id": "H07", "group": W, "question": "In the inventory count of 26 December 2002, which warehouse had the most units on hand?",
     "gold_sql": "SELECT w_warehouse_name, sum(inv_quantity_on_hand) AS units FROM inventory "
                 "JOIN date_dim ON inv_date_sk = d_date_sk JOIN warehouse ON inv_warehouse_sk = w_warehouse_sk "
                 "WHERE d_date = DATE '2002-12-26' GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 1, "rank_by": "units", "answer_keys": ["w_warehouse_name"]},
    {"id": "H08", "group": W, "question": "What was the average price per unit of Books sold on the website in 2001?",
     "gold_sql": f"SELECT round(avg(ws_sales_price), 2) AS avg_price FROM {WS} "
                 "WHERE d_year = 2001 AND i_category = 'Books'",
     "answer_keys": ["avg_price"]},
    {"id": "H09", "group": W, "question": "How much revenue did female customers generate in our stores in 2001?",
     "gold_sql": "SELECT round(sum(ss_net_paid), 2) AS revenue FROM store_sales "
                 "JOIN date_dim ON ss_sold_date_sk = d_date_sk "
                 "JOIN customer_demographics ON ss_cdemo_sk = cd_demo_sk "
                 "WHERE d_year = 2001 AND cd_gender = 'F'",
     "answer_keys": ["revenue"]},
    {"id": "H10", "group": W, "question": "Customers with which education level brought in the most catalog revenue in 2002?",
     "gold_sql": "SELECT cd_education_status, round(sum(cs_net_paid), 2) AS revenue FROM catalog_sales "
                 "JOIN date_dim ON cs_sold_date_sk = d_date_sk "
                 "JOIN customer_demographics ON cs_bill_cdemo_sk = cd_demo_sk "
                 "WHERE d_year = 2002 GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 1, "rank_by": "revenue", "answer_keys": ["cd_education_status"]},
    {"id": "H11", "group": W, "question": "How many different customers bought something on the website in 2000?",
     "gold_sql": "SELECT count(DISTINCT ws_bill_customer_sk) AS customers FROM web_sales "
                 "JOIN date_dim ON ws_sold_date_sk = d_date_sk WHERE d_year = 2000",
     "answer_keys": ["customers"]},
    {"id": "H12", "group": W, "question": "Which 5 Music items (item IDs) sold the most units on the website in 2002?",
     "gold_sql": f"SELECT i_item_id, sum(ws_quantity) AS units FROM {WS} "
                 "WHERE d_year = 2002 AND i_category = 'Music' GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 5, "rank_by": "units", "ordered": True, "answer_keys": ["i_item_id"]},
    {"id": "H13", "group": W, "question": "What was our total profit on catalog sales of Jewelry in 2002?",
     "gold_sql": f"SELECT round(sum(cs_net_profit), 2) AS profit FROM {CS} "
                 "WHERE d_year = 2002 AND i_category = 'Jewelry'",
     "answer_keys": ["profit"]},
    {"id": "H14", "group": W, "question": "Which billing state had the most catalog units sold in 2002?",
     "gold_sql": "SELECT ca_state, sum(cs_quantity) AS units FROM catalog_sales "
                 "JOIN date_dim ON cs_sold_date_sk = d_date_sk "
                 "JOIN customer_address ON cs_bill_addr_sk = ca_address_sk "
                 "WHERE d_year = 2002 AND ca_state IS NOT NULL GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 1, "rank_by": "units", "answer_keys": ["ca_state"]},
    {"id": "H15", "group": W, "question": "How many catalog returns of Electronics were there in 2001?",
     "gold_sql": f"SELECT count(*) AS returns FROM {CR} WHERE d_year = 2001 AND i_category = 'Electronics'",
     "answer_keys": ["returns"]},
    {"id": "H16", "group": W, "question": "What was the total amount of web returns in 2001?",
     "gold_sql": "SELECT round(sum(wr_return_amt), 2) AS return_amt FROM web_returns "
                 "JOIN date_dim ON wr_returned_date_sk = d_date_sk WHERE d_year = 2001",
     "answer_keys": ["return_amt"]},
    {"id": "H17", "group": W, "question": "Which Home class had the highest catalog revenue in 2000?",
     "gold_sql": f"SELECT i_class, round(sum(cs_net_paid), 2) AS revenue FROM {CS} "
                 "WHERE d_year = 2000 AND i_category = 'Home' GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 1, "rank_by": "revenue", "answer_keys": ["i_class"]},
    {"id": "H18", "group": W, "question": "In which quarter of 2002 was web revenue highest?",
     "gold_sql": f"SELECT d_qoy AS quarter, round(sum(ws_net_paid), 2) AS revenue FROM {WS} "
                 "WHERE d_year = 2002 GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 1, "rank_by": "revenue", "answer_keys": ["quarter"], "alias_kind": "quarter"},
    {"id": "H19", "group": W, "question": "By what percentage did catalog revenue change from 2000 to 2001?",
     "gold_sql": "WITH y AS (SELECT d_year, sum(cs_net_paid) AS r FROM catalog_sales "
                 "JOIN date_dim ON cs_sold_date_sk = d_date_sk WHERE d_year IN (2000, 2001) GROUP BY 1) "
                 "SELECT round(100.0 * ((SELECT r FROM y WHERE d_year = 2001) - "
                 "(SELECT r FROM y WHERE d_year = 2000)) / (SELECT r FROM y WHERE d_year = 2000), 2) "
                 "AS pct_change",
     "answer_keys": ["pct_change"]},
    {"id": "H20", "group": W, "question": "What share of 2001 catalog revenue, in percent, came from Electronics?",
     "gold_sql": f"SELECT round(100.0 * sum(CASE WHEN i_category = 'Electronics' THEN cs_net_paid END) "
                 f"/ sum(cs_net_paid), 2) AS pct FROM {CS} WHERE d_year = 2001",
     "answer_keys": ["pct"]},
    {"id": "H21", "group": W, "question": "On which day of the week did we have the most store sales line items in 2002?",
     "gold_sql": "SELECT d_day_name, count(*) AS lines FROM store_sales "
                 "JOIN date_dim ON ss_sold_date_sk = d_date_sk WHERE d_year = 2002 GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 1, "rank_by": "lines", "answer_keys": ["d_day_name"]},
    {"id": "H22", "group": W, "question": "How many units of Sports items did our stores sell in 1999?",
     "gold_sql": f"SELECT sum(ss_quantity) AS units FROM {SS} WHERE d_year = 1999 AND i_category = 'Sports'",
     "answer_keys": ["units"]},
    {"id": "H23", "group": W, "question": "Which 3 Children classes had the most web returns in 2002?",
     "gold_sql": f"SELECT i_class, count(*) AS returns FROM {WR} "
                 "WHERE d_year = 2002 AND i_category = 'Children' GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 3, "rank_by": "returns", "ordered": True, "answer_keys": ["i_class"]},
    {"id": "H24", "group": W, "question": "What was the most common reason given for catalog returns in 2001?",
     "gold_sql": "SELECT r_reason_desc, count(*) AS returns FROM catalog_returns "
                 "JOIN date_dim ON cr_returned_date_sk = d_date_sk JOIN reason ON cr_reason_sk = r_reason_sk "
                 "WHERE d_year = 2001 GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 1, "rank_by": "returns", "answer_keys": ["r_reason_desc"]},
    {"id": "H25", "group": W, "question": "How many web sales line items of Women's products were there in 2000?",
     "gold_sql": f"SELECT count(*) AS lines FROM {WS} WHERE d_year = 2000 AND i_category = 'Women'",
     "answer_keys": ["lines"]},

    # ------------------------------------------------------------------ reviews
    {"id": "H26", "group": R, "question": "Do customers say their stereo equipment gets hot or overheats?",
     "review_rule": "tpcds_class = 'stereo' AND rating <= 3 AND regexp_matches(lower(text), 'overheat|\\bhot\\b|heat')"},
    {"id": "H27", "group": R, "question": "What failures do customers report with hard drives?",
     "review_rule": "tpcds_class = 'disk drives' AND rating <= 2 AND regexp_matches(lower(text), 'fail|died|dead|click|stopped working|corrupt')"},
    {"id": "H28", "group": R, "question": "Do people complain about dead or stuck pixels on monitors?",
     "review_rule": "tpcds_class = 'monitors' AND rating <= 3 AND regexp_matches(lower(text), 'pixel')"},
    {"id": "H29", "group": R, "question": "What do happy buyers say about camcorder video quality?",
     "review_rule": "tpcds_class = 'camcorders' AND rating >= 4 AND regexp_matches(lower(text), 'video|footage|picture|image')"},
    {"id": "H30", "group": R, "question": "Do bathroom products rust or grow mold, according to reviews?",
     "review_rule": "tpcds_class = 'bathroom' AND rating <= 3 AND regexp_matches(lower(text), 'rust|mold|mould|mildew')"},
    {"id": "H31", "group": R, "question": "What do customers report about lamps that stop working or flicker?",
     "review_rule": "tpcds_class = 'lighting' AND rating <= 2 AND regexp_matches(lower(text), 'stopped working|quit working|not work|doesn.t work|died|dead|flicker|broke')"},
    {"id": "H32", "group": R, "question": "What do parents say about kids' products breaking?",
     "review_rule": "tpcds_class = 'kids' AND rating <= 2 AND regexp_matches(lower(text), 'broke|broken|break|crack|fell apart')"},
    {"id": "H33", "group": R, "question": "Is rust or spotting a common complaint about our flatware?",
     "review_rule": "tpcds_class = 'flatware' AND rating <= 3 AND regexp_matches(lower(text), 'rust|spot|stain')"},

    # --------------------------------------------------------------------- both
    {"id": "H34", "group": B, "question": "How many web returns of monitors were there in 2002, and what do unhappy monitor buyers say?",
     "gold_sql": f"SELECT count(*) AS returns FROM {WR} WHERE d_year = 2002 AND i_category = 'Electronics' AND i_class = 'monitors'",
     "answer_keys": ["returns"],
     "review_rule": "tpcds_class = 'monitors' AND rating <= 2"},
    {"id": "H35", "group": B, "question": "What was catalog revenue for lighting in 2001, and what do customers complain about with our lamps?",
     "gold_sql": f"SELECT round(sum(cs_net_paid), 2) AS revenue FROM {CS} WHERE d_year = 2001 AND i_category = 'Home' AND i_class = 'lighting'",
     "answer_keys": ["revenue"],
     "review_rule": "tpcds_class = 'lighting' AND rating <= 2"},
    {"id": "H36", "group": B, "question": "Which Home class sold the most units on the website in 2002, and what do customers praise about it?",
     "gold_sql": f"SELECT i_class, sum(ws_quantity) AS units FROM {WS} WHERE d_year = 2002 AND i_category = 'Home' GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 1, "rank_by": "units", "answer_keys": ["i_class"],
     "review_rule": "tpcds_class = '{top_class}' AND rating >= 4"},
    {"id": "H37", "group": B, "question": "How many catalog returns of disk drives were there in 2001, and why are customers unhappy with them?",
     "gold_sql": f"SELECT count(*) AS returns FROM {CR} WHERE d_year = 2001 AND i_category = 'Electronics' AND i_class = 'disk drives'",
     "answer_keys": ["returns"],
     "review_rule": "tpcds_class = 'disk drives' AND rating <= 2"},
    {"id": "H38", "group": B, "question": "What was the total value of store returns for bathroom products in 2002, and what do customers dislike about them?",
     "gold_sql": f"SELECT round(sum(sr_return_amt), 2) AS return_amt FROM {SR} WHERE d_year = 2002 AND i_category = 'Home' AND i_class = 'bathroom'",
     "answer_keys": ["return_amt"],
     "review_rule": "tpcds_class = 'bathroom' AND rating <= 2"},
    {"id": "H39", "group": B, "question": "Which Home class had the most catalog returns in 2001, and what do dissatisfied customers say about it?",
     "gold_sql": f"SELECT i_class, count(*) AS returns FROM {CR} WHERE d_year = 2001 AND i_category = 'Home' GROUP BY 1 ORDER BY 2 DESC, 1",
     "top": 1, "rank_by": "returns", "answer_keys": ["i_class"],
     "review_rule": "tpcds_class = '{top_class}' AND rating <= 2"},
    {"id": "H40", "group": B, "question": "How many units of stereo equipment did our stores sell in 2002, and what do buyers like about it?",
     "gold_sql": f"SELECT sum(ss_quantity) AS units FROM {SS} WHERE d_year = 2002 AND i_category = 'Electronics' AND i_class = 'stereo'",
     "answer_keys": ["units"],
     "review_rule": "tpcds_class = 'stereo' AND rating >= 4"},
]
