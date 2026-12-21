"""Plain-English documentation of the TPC-DS warehouse, for schema retrieval.

Three parts:

* TABLE_DOCS: one hand-written sentence per table (what a row is).
* Column descriptions are generated from TPC-DS naming: a table prefix
  (ss_, sr_, i_, ...) plus words and abbreviations expanded from WORDS, with
  overrides in COLUMN_NOTES for the columns business questions hinge on.
* Join keys come from the `_sk` suffix: `*_item_sk` joins item.i_item_sk,
  `*_date_sk` joins date_dim.d_date_sk, and so on (KEY_TARGETS).

GLOSSARY is a small semantic layer: business terms ("revenue", "state",
"return reason") mapped to the columns that define them and the tables they
need, the kind of definitions a data team publishes. Caveat: it was written by
the same person as the first 50 evaluation questions and encodes the same
definitions their gold queries use (for example revenue = net paid). The
expanded question set should include questions written without reference to
it, to measure how much of any gain carries over.
"""

from __future__ import annotations

TABLE_DOCS: dict[str, str] = {
    "store_sales": "One row per item sold in a physical store, per ticket (transaction line).",
    "store_returns": "One row per item returned to a physical store (a store return record).",
    "web_sales": "One row per item sold on the website, per order line.",
    "web_returns": "One row per item returned from a web order.",
    "catalog_sales": "One row per item sold through the catalog channel, per order line.",
    "catalog_returns": "One row per item returned from a catalog order.",
    "inventory": "Weekly quantity on hand per item and warehouse.",
    "date_dim": "Calendar: one row per day, with year, quarter, month and day attributes.",
    "time_dim": "Time of day: one row per second, with hour, minute and shift.",
    "item": "Products: one row per item version, with category, class, brand and price.",
    "customer": "Customers: name, birth date, email and current address and demographics.",
    "customer_address": "Customer addresses: street, city, county, state, zip, country.",
    "customer_demographics": "Customer demographic profiles: gender, marital status, education, credit rating.",
    "household_demographics": "Household profiles: income band, buy potential, dependents, vehicles.",
    "income_band": "Income bands: lower and upper bound of yearly income.",
    "store": "Physical stores: name, size, manager, address and market.",
    "promotion": "Promotions: name, cost, channels used and active dates.",
    "reason": "Return reasons: the reason a customer gave for returning an item.",
    "ship_mode": "Shipping modes: type, carrier and contract.",
    "warehouse": "Warehouses that hold inventory: name, size and address.",
    "call_center": "Call centers that take catalog orders: name, manager, market.",
    "catalog_page": "Catalog pages: catalog number, page number, department.",
    "web_site": "Websites: name, market, manager and company.",
    "web_page": "Web pages: URL, type and content counts.",
}

# Abbreviations and words used in TPC-DS column names.
WORDS: dict[str, str] = {
    "sk": "key", "id": "business ID", "amt": "amount", "ext": "extended (quantity x unit)",
    "qoy": "quarter of year (1-4)", "moy": "month of year (1-12)", "dom": "day of month",
    "dow": "day of week (0-6)", "fy": "fiscal year", "seq": "sequence number",
    "cdemo": "customer demographics", "hdemo": "household demographics", "addr": "address",
    "promo": "promotion", "inc": "including", "mkt": "market", "sq": "square", "ft": "feet",
    "gmt": "GMT", "dep": "dependents", "manufact": "manufacturer", "qty": "quantity",
    "desc": "description", "num": "number", "cust": "customer", "ly": "last year",
    "lq": "last quarter", "rec": "record",
}

# Overrides for columns that business questions depend on.
COLUMN_NOTES: dict[str, str] = {
    "net_paid": "amount paid after discounts and coupons, excluding tax and shipping (revenue)",
    "net_paid_inc_tax": "net paid plus tax",
    "net_profit": "profit: net paid minus cost of goods",
    "sales_price": "unit price actually charged",
    "list_price": "unit list price before discounts",
    "quantity": "units sold on this line",
    "return_quantity": "units returned on this line",
    "return_amt": "amount refunded for the returned units, excluding tax",
    "net_loss": "loss to the business from this return",
    "sold_date_sk": "date of sale, joins date_dim.d_date_sk",
    "returned_date_sk": "date of return, joins date_dim.d_date_sk",
    "year": "calendar year",
    "category": "product category, e.g. Electronics, Home, Books",
    "class": "product class within the category, e.g. audio, televisions, bedding",
    "state": "two-letter US state code",
    "reason_desc": "the return reason as text",
    "promo_name": "promotion name",
    "ticket_number": "store transaction number (with item key, links a return to its sale)",
    "order_number": "order number (with item key, links a return to its sale)",
}

# Which dimension a `*_<entity>_sk` column joins to.
KEY_TARGETS: dict[str, str] = {
    "date_sk": "date_dim.d_date_sk",
    "time_sk": "time_dim.t_time_sk",
    "item_sk": "item.i_item_sk",
    "customer_sk": "customer.c_customer_sk",
    "cdemo_sk": "customer_demographics.cd_demo_sk",
    "hdemo_sk": "household_demographics.hd_demo_sk",
    "addr_sk": "customer_address.ca_address_sk",
    "store_sk": "store.s_store_sk",
    "promo_sk": "promotion.p_promo_sk",
    "reason_sk": "reason.r_reason_sk",
    "warehouse_sk": "warehouse.w_warehouse_sk",
    "ship_mode_sk": "ship_mode.sm_ship_mode_sk",
    "call_center_sk": "call_center.cc_call_center_sk",
    "catalog_page_sk": "catalog_page.cp_catalog_page_sk",
    "web_page_sk": "web_page.wp_web_page_sk",
    "site_sk": "web_site.web_site_sk",
    "income_band_sk": "income_band.ib_income_band_sk",
}

# Returns link back to the sale they came from.
RETURN_LINKS: dict[str, str] = {
    "store_returns": "sr_item_sk = ss_item_sk AND sr_ticket_number = ss_ticket_number (store_sales)",
    "catalog_returns": "cr_item_sk = cs_item_sk AND cr_order_number = cs_order_number (catalog_sales)",
    "web_returns": "wr_item_sk = ws_item_sk AND wr_order_number = ws_order_number (web_sales)",
}


# Business terms: (keywords that signal the term, definition, tables it needs).
GLOSSARY: list[tuple[tuple[str, ...], str, tuple[str, ...]]] = [
    (("revenue", "sales amount", "net paid"),
     "Revenue = sum of the channel's net_paid (ss_net_paid, ws_net_paid, cs_net_paid).", ()),
    (("profit",), "Profit = sum of *_net_profit.", ()),
    (("return",),
     "A return record is one row of a *_returns table; count rows to count returns. "
     "Return amount = sum of *_return_amt. Use the return date (*_returned_date_sk) for the year. "
     "To rank or compare by returns (most returns, top reasons or classes for returns), "
     "count return records; sum *_return_amt only when an amount or value is asked for.",
     ()),
    (("year", "quarter", "month", "2000", "2001", "2002", "1999", "1998"),
     "Dates: join *_date_sk to date_dim.d_date_sk; use d_year, d_qoy (quarter 1-4), d_moy (month 1-12).",
     ("date_dim",)),
    (("category", "class", "product", "item", "electronics", "home", "books", "brand"),
     "Products: join *_item_sk to item.i_item_sk; item.i_category and item.i_class hold the "
     "category (e.g. 'Electronics', 'Home') and class (e.g. 'audio', 'bedding').",
     ("item",)),
    (("state", "states"),
     "A customer's state: customer_address.ca_state. Web/catalog sales carry the billing address "
     "(*_bill_addr_sk); store returns reach it via customer (sr_customer_sk -> "
     "c_customer_sk, c_current_addr_sk -> ca_address_sk).",
     ("customer_address", "customer")),
    (("reason",), "Return reasons: join *_reason_sk to reason.r_reason_sk; text in r_reason_desc.",
     ("reason",)),
    (("promotion", "promo"), "Promotions: join *_promo_sk to promotion.p_promo_sk; name in p_promo_name.",
     ("promotion",)),
]


def column_description(table_prefix: str, column: str) -> str:
    """Readable description of a column from its TPC-DS name."""
    name = column[len(table_prefix) + 1 :] if column.startswith(table_prefix + "_") else column
    if name in COLUMN_NOTES:
        return COLUMN_NOTES[name]
    if name.endswith("_sk"):
        for suffix, target in KEY_TARGETS.items():
            if name.endswith(suffix):
                words = " ".join(WORDS.get(w, w) for w in name[: -len(suffix)].split("_") if w)
                return f"{(words + ' ') if words else ''}key, joins {target}".strip()
    return " ".join(WORDS.get(w, w) for w in name.split("_"))


def join_target(table_prefix: str, column: str) -> str | None:
    name = column[len(table_prefix) + 1 :] if column.startswith(table_prefix + "_") else column
    if not name.endswith("_sk"):
        return None
    for suffix, target in KEY_TARGETS.items():
        if name.endswith(suffix):
            return target
    return None
