"""Forecast error summaries in original MW and normalized percentages."""
import numpy as np
import pandas as pd


def forecast_metrics(predictions):
    keys = ["zone", "target_time_utc"]
    if predictions.empty or predictions.duplicated(keys).any():
        raise ValueError("Evaluation requires one prediction per target key")
    values = predictions[["actual_mw", "predicted_mw"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values[:, 0] <= 0).any():
        raise ValueError("Metrics require finite predictions and real positive actuals")
    error = predictions["predicted_mw"] - predictions["actual_mw"]
    errors = pd.DataFrame({"zone": predictions["zone"], "actual_mw": predictions["actual_mw"],
                           "abs_error": error.abs(), "squared_error": error.pow(2)})
    table = errors.groupby("zone", observed=True).agg(
        observations=("abs_error", "size"), mean_actual_mw=("actual_mw", "mean"),
        mae_mw=("abs_error", "mean"), mse=("squared_error", "mean"),
    )
    table["rmse_mw"] = np.sqrt(table.pop("mse"))
    denominator = table["mean_actual_mw"].where(table["mean_actual_mw"] > 0)
    table["nmae_pct"] = 100 * table["mae_mw"] / denominator
    table["nrmse_pct"] = 100 * table["rmse_mw"] / denominator
    summary = {
        "observations": len(predictions), "zones": len(table),
        "pooled_mae_mw": float(errors["abs_error"].mean()),
        "pooled_rmse_mw": float(np.sqrt(errors["squared_error"].mean())),
        "macro_nmae_pct": float(table["nmae_pct"].mean()),
        "macro_nrmse_pct": float(table["nrmse_pct"].mean()),
    }
    return table.reset_index(), summary
