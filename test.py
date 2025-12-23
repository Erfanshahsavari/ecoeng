import json
import numpy as np
import pandas as pd

def load_stats(csv_path):
    df = pd.read_csv(csv_path)
    if "class_id" not in df.columns:
        raise ValueError("CSV must contain 'class_id'")
    return df

def aggregate_over_files(df):
    group_cols = ["class_id"]
    if "class_name" in df.columns:
        group_cols.append("class_name")

    agg_dict = {}
    for col in ["pixels", "layers_with_class", "layers_total"]:
        if col in df.columns:
            agg_dict[col] = "sum"

    if not agg_dict:
        raise ValueError("No valid columns for aggregation")

    grouped = df.groupby(group_cols, as_index=False).agg(agg_dict)
    grouped = grouped.sort_values("class_id").reset_index(drop=True)
    return grouped

def class_balanced_weights(n, beta=0.999, eps=1e-12):
    n = np.array(n, dtype=float)
    n_safe = np.maximum(n, 1.0)
    denom = 1.0 - np.power(beta, n_safe)
    w = (1.0 - beta) / (denom + eps)
    return w

def compute_weights(stats_df, basis="layers_with_class", beta=0.999,
                    normalize_mean=True, clip_min=None, clip_max=None):
    if basis not in stats_df.columns:
        raise ValueError(f"Column '{basis}' not found")

    n = stats_df[basis].to_numpy(dtype=float)
    w = class_balanced_weights(n, beta)

    if normalize_mean:
        w = w / (np.mean(w) + 1e-12)

    if clip_min is not None or clip_max is not None:
        lo = -np.inf if clip_min is None else clip_min
        hi = np.inf if clip_max is None else clip_max
        w = np.clip(w, lo, hi)
        if normalize_mean:
            w = w / (np.mean(w) + 1e-12)

    out = stats_df.copy()
    out["n_c"] = n
    out["weight"] = w
    return out

def weights_as_dict(weights_df):
    return {int(row["class_id"]): float(row["weight"]) for _, row in weights_df.iterrows()}

def save_weights_json(weights_df, out_path, extra=None):
    payload = {
        "weights": weights_as_dict(weights_df),
        "meta": extra or {}
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

def main():
    csv_file = "ALL_FILES_class_stats_merged.csv"
    df = load_stats(csv_file)
    stats = aggregate_over_files(df)

    wdf = compute_weights(stats, basis="layers_with_class", beta=0.999,
                          normalize_mean=True, clip_max=10.0)

    cols_to_show = ["class_id"]
    if "class_name" in wdf.columns:
        cols_to_show.append("class_name")
    cols_to_show += ["n_c", "weight"]
    if "pixels" in wdf.columns:
        cols_to_show.append("pixels")

    print("\n=== Class Weights ===")
    print(wdf[cols_to_show].to_string(index=False))

    save_weights_json(wdf, "class_weights_layers.json",
                      extra={"basis": "layers_with_class", "beta": 0.999,
                             "normalize_mean_to_1": True, "clip_max": 10.0})

    print("\nSaved -> class_weights_layers.json")

if __name__ == "__main__":
    main()
