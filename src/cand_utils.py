import numpy as np
import pandas as pd

def build_item_pop_features(transactions):
    df = transactions[["t_dat", "article_id"]].copy()
    if df["t_dat"].dtype == "object":
        df["t_dat"] = pd.to_datetime(df["t_dat"])

    if df.empty:
        return pd.DataFrame(columns=[
            "article_id",
            "cnt_7d", "cnt_30d", "cnt_90d",
            "tw_90d", "trend_7_over_30",
            "rank_pop_7d", "rank_trend",
        ])

    as_of = df["t_dat"].max().normalize() + pd.Timedelta(days=1)

    lo = as_of - pd.Timedelta(days=90)
    df = df[(df["t_dat"] >= lo) & (df["t_dat"] < as_of)].copy()
    if df.empty:
        return pd.DataFrame(columns=[
            "article_id",
            "cnt_7d", "cnt_30d", "cnt_90d",
            "tw_90d", "trend_7_over_30",
            "rank_pop_7d", "rank_trend",
        ])

    days_ago = (as_of - df["t_dat"]).dt.days.to_numpy(dtype=np.int16)

    df["cnt_7d"]  = (days_ago < 7).astype(np.uint16)
    df["cnt_30d"] = (days_ago < 30).astype(np.uint16)
    df["cnt_90d"] = 1

    df["tw_90d"] = (1.0 / (days_ago.astype(np.float32) + 1.0)).astype(np.float32)

    pop = (
        df.groupby("article_id", sort=False)
          .agg(
              cnt_7d=("cnt_7d", "sum"),
              cnt_30d=("cnt_30d", "sum"),
              cnt_90d=("cnt_90d", "sum"),
              tw_90d=("tw_90d", "sum"),
          )
          .reset_index()
    )

    pop["trend_7_over_30"] = (pop["cnt_7d"] / 7.0) / ((pop["cnt_30d"] + 1e-3) / 30.0)
    pop["rank_pop_7d"] = pop["cnt_7d"].rank(method="first", ascending=False).astype(np.int32)
    pop["rank_trend"] = pop["trend_7_over_30"].rank(method="first", ascending=False).astype(np.int32)

    return pop


def add_item_pop_features(candidates, item_pop):
    out = candidates.merge(item_pop, on="article_id", how="left")

    fill_zero = ["cnt_7d", "cnt_30d", "cnt_90d", "tw_90d", "trend_7_over_30"]
    for c in fill_zero:
        if c in out.columns:
            out[c] = out[c].fillna(0)

    if "rank_pop_7d" in out.columns:
        out["rank_pop_7d"] = out["rank_pop_7d"].fillna(out["rank_pop_7d"].max() + 1).astype(np.int32)
    if "rank_trend" in out.columns:
        out["rank_trend"] = out["rank_trend"].fillna(out["rank_trend"].max() + 1).astype(np.int32)

    return out


def build_segment_popularity(
    transactions,
    customers,
    days: int = 7,
    top_per_segment: int = 300,
):
    trn = transactions[["t_dat", "customer_id", "article_id"]].copy()
    cus = customers[["customer_id", "age", "postal_code"]].copy()

    if trn["t_dat"].dtype == "object":
        trn["t_dat"] = pd.to_datetime(trn["t_dat"])

    as_of = trn["t_dat"].max().normalize() + pd.Timedelta(days=1)
    lo = as_of - pd.Timedelta(days=days)

    trn = trn[(trn["t_dat"] >= lo) & (trn["t_dat"] < as_of)].copy()
    if trn.empty:
        return pd.DataFrame(columns=["age_bin5", "postal_code", "article_id", "cnt", "rank"])

    cus["age_bin5"] = np.where(
        cus["age"].isna(),
        -1,
        (cus["age"].astype(np.int32) // 5).clip(lower=0, upper=200).astype(np.int32)
    )
    cus["postal_code"] = cus["postal_code"].fillna("NA").astype(str)

    trn = trn.merge(cus[["customer_id", "age_bin5", "postal_code"]], on="customer_id", how="left")
    trn["age_bin5"] = trn["age_bin5"].fillna(-1).astype(np.int32)
    trn["postal_code"] = trn["postal_code"].fillna("NA").astype(str)

    g = (
        trn.groupby(["age_bin5", "postal_code", "article_id"], sort=False)
           .size()
           .rename("cnt")
           .reset_index()
    )

    g = g.sort_values(["age_bin5", "postal_code", "cnt"], ascending=[True, True, False])
    g["rank"] = g.groupby(["age_bin5", "postal_code"], sort=False).cumcount().astype(np.int32) + 1
    g = g[g["rank"] <= int(top_per_segment)].reset_index(drop=True)

    return g

def build_item_neighbors(
    transactions,
    by: str = "sequence",
    days: int = 90,
    max_gap_days: int = 14,
    top_per_item: int = 200,
    min_cnt: int = 2,
):
    trn = transactions[["t_dat", "customer_id", "article_id"]].copy()
    if trn["t_dat"].dtype == "object":
        trn["t_dat"] = pd.to_datetime(trn["t_dat"])

    if trn.empty:
        return pd.DataFrame(columns=["src_article_id", "dst_article_id", "cnt", "rank"])

    as_of = trn["t_dat"].max().normalize() + pd.Timedelta(days=1)
    lo = as_of - pd.Timedelta(days=days)
    trn = trn[(trn["t_dat"] >= lo) & (trn["t_dat"] < as_of)].copy()
    if trn.empty:
        return pd.DataFrame(columns=["src_article_id", "dst_article_id", "cnt", "rank"])

    if by == "sequence":
        trn = trn.sort_values(["customer_id", "t_dat"], kind="mergesort")
        trn["prev_article_id"] = trn.groupby("customer_id", sort=False)["article_id"].shift(1)
        trn["prev_t_dat"] = trn.groupby("customer_id", sort=False)["t_dat"].shift(1)
        trn = trn.dropna(subset=["prev_article_id", "prev_t_dat"]).copy()

        gap = (trn["t_dat"] - trn["prev_t_dat"]).dt.days
        trn = trn[(gap >= 0) & (gap <= max_gap_days)].copy()

        pairs = trn[["prev_article_id", "article_id"]].rename(
            columns={"prev_article_id": "src_article_id", "article_id": "dst_article_id"}
        )
        pairs = pairs[pairs["src_article_id"] != pairs["dst_article_id"]]

    elif by == "day_basket":
        trn["day"] = trn["t_dat"].dt.floor("D")
        trn = trn.drop_duplicates(["customer_id", "day", "article_id"])
        grouped = trn.groupby(["customer_id", "day"], sort=False)["article_id"].apply(list)
        src_list = []
        dst_list = []
        for items in grouped:
            if len(items) < 2:
                continue

            for i in items:
                for j in items:
                    if i != j:
                        src_list.append(i)
                        dst_list.append(j)
        pairs = pd.DataFrame({"src_article_id": src_list, "dst_article_id": dst_list})
    else:
        raise ValueError('by must be "sequence" or "day_basket"')

    if pairs.empty:
        return pd.DataFrame(columns=["src_article_id", "dst_article_id", "cnt", "rank"])


    cnt = (
        pairs.groupby(["src_article_id", "dst_article_id"], sort=False)
             .size()
             .rename("cnt")
             .reset_index()
    )
    cnt = cnt[cnt["cnt"] >= int(min_cnt)].copy()
    if cnt.empty:
        return pd.DataFrame(columns=["src_article_id", "dst_article_id", "cnt", "rank"])

    cnt = cnt.sort_values(["src_article_id", "cnt"], ascending=[True, False])
    cnt["rank"] = cnt.groupby("src_article_id", sort=False).cumcount().astype(np.int32) + 1
    cnt = cnt[cnt["rank"] <= int(top_per_item)].reset_index(drop=True)

    return cnt

def build_catalog_tops_by_attributes(
    transactions,
    articles,
    attr_cols,
    days: int = 7,
    top_per_value: int = 300,
):
    trn = transactions[["t_dat", "article_id"]].copy()
    art = articles[["article_id"] + attr_cols].copy()

    if trn["t_dat"].dtype == "object":
        trn["t_dat"] = pd.to_datetime(trn["t_dat"])

    if trn.empty:
        return pd.DataFrame(columns=["attr", "attr_value", "article_id", "cnt", "rank"])

    as_of = trn["t_dat"].max().normalize() + pd.Timedelta(days=1)
    lo = as_of - pd.Timedelta(days=days)
    trn = trn[(trn["t_dat"] >= lo) & (trn["t_dat"] < as_of)].copy()

    if trn.empty:
        return pd.DataFrame(columns=["attr", "attr_value", "article_id", "cnt", "rank"])

    item_cnt = (
        trn.groupby("article_id", sort=False)
           .size()
           .rename("cnt")
           .reset_index()
    )

    item_cnt = item_cnt.merge(art, on="article_id", how="left")

    out_parts = []
    for col in attr_cols:
        tmp = item_cnt[["article_id", "cnt", col]].copy()
        tmp = tmp.dropna(subset=[col])
        if tmp.empty:
            continue

        tmp["attr"] = col
        tmp["attr_value"] = tmp[col].astype(str)

        tmp = tmp[["attr", "attr_value", "article_id", "cnt"]]
        tmp = tmp.sort_values(["attr", "attr_value", "cnt"], ascending=[True, True, False])
        tmp["rank"] = tmp.groupby(["attr", "attr_value"], sort=False).cumcount().astype(np.int32) + 1
        tmp = tmp[tmp["rank"] <= int(top_per_value)]
        out_parts.append(tmp)

    if not out_parts:
        return pd.DataFrame(columns=["attr", "attr_value", "article_id", "cnt", "rank"])

    out = pd.concat(out_parts, ignore_index=True)
    return out


def build_user_history_features(
    transactions,
    last_k: int = 20,
):
    trn = transactions[["t_dat", "customer_id", "article_id"]].copy()
    if trn["t_dat"].dtype == "object":
        trn["t_dat"] = pd.to_datetime(trn["t_dat"])

    if trn.empty:
        user_feat = pd.DataFrame(columns=["customer_id","last_purchase_date","cnt_7d","cnt_30d","cnt_90d","is_cold_90d"])
        user_last_items = pd.DataFrame(columns=["customer_id","last_items"])
        return user_feat, user_last_items

    as_of = trn["t_dat"].max().normalize() + pd.Timedelta(days=1)

    last_dt = trn.groupby("customer_id", sort=False)["t_dat"].max().rename("last_purchase_date").reset_index()

    def _count_window(days):
        lo = as_of - pd.Timedelta(days=days)
        w = trn[(trn["t_dat"] >= lo) & (trn["t_dat"] < as_of)]
        return w.groupby("customer_id", sort=False).size().rename(f"cnt_{days}d").reset_index()

    cnt7 = _count_window(7)
    cnt30 = _count_window(30)
    cnt90 = _count_window(90)

    user_feat = last_dt.merge(cnt7, on="customer_id", how="left") \
                       .merge(cnt30, on="customer_id", how="left") \
                       .merge(cnt90, on="customer_id", how="left")

    user_feat["cnt_7d"] = user_feat["cnt_7d"].fillna(0).astype(np.int32)
    user_feat["cnt_30d"] = user_feat["cnt_30d"].fillna(0).astype(np.int32)
    user_feat["cnt_90d"] = user_feat["cnt_90d"].fillna(0).astype(np.int32)

    user_feat["is_cold_90d"] = (user_feat["cnt_90d"] == 0).astype(np.int8)

    trn_sorted = trn.sort_values(["customer_id", "t_dat"], kind="mergesort")
    tail = trn_sorted.groupby("customer_id", sort=False).tail(last_k)
    user_last_items = (
        tail.groupby("customer_id", sort=False)["article_id"]
            .apply(list)
            .rename("last_items")
            .reset_index()
    )

    return user_feat, user_last_items
