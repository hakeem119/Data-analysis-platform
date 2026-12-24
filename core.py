"""Core data cleaning, EDA, preprocessing, and export utilities.

Designed to work dynamically on any CSV/Excel dataset without hardcoded
column names. Compatible with pandas 2.x and 3.x.
"""

from __future__ import annotations

import io
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

UNKNOWN_MARKERS: set[str] = {
    "",
    "unknown",
    "n/a",
    "not specified",
    "null",
    "none",
}
ALLOWED_EXTENSIONS: tuple[str, ...] = (".csv", ".xlsx", ".xls")
MAX_FILE_BYTES: int = 200 * 1024 * 1024  # 200 MB upload guard
SCATTER_SAMPLE_LIMIT: int = 5000


def sanitize_filename(name: str, fallback: str = "export") -> str:
    """Return a filesystem-safe download filename stem."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._")
    return cleaned[:100] if cleaned else fallback


def get_column_types(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split columns into numeric (excluding bool) and non-numeric lists."""
    num_cols = [
        col
        for col in df.columns
        if pd.api.types.is_numeric_dtype(df[col])
        and not pd.api.types.is_bool_dtype(df[col])
    ]
    cat_cols = [col for col in df.columns if col not in num_cols]
    return num_cols, cat_cols


def get_text_columns(df: pd.DataFrame) -> list[str]:
    """Return object/string/category columns safely across pandas versions."""
    return [
        col
        for col in df.columns
        if not pd.api.types.is_numeric_dtype(df[col])
        and not pd.api.types.is_datetime64_any_dtype(df[col])
        and not pd.api.types.is_bool_dtype(df[col])
    ]


def get_excel_sheets(file: Any) -> list[str]:
    """Read available sheet names from an Excel upload buffer."""
    file.seek(0)
    with pd.ExcelFile(file) as excel_file:
        sheets = list(excel_file.sheet_names)
    file.seek(0)
    return sheets


def load_data(file: Any, filename: str, sheet_name: str | int = 0) -> pd.DataFrame:
    """Load a CSV or Excel dataset with encoding fallback and validation."""
    lower_name = filename.lower()
    if not lower_name.endswith(ALLOWED_EXTENSIONS):
        raise ValueError(f"Unsupported file format. Allowed: {ALLOWED_EXTENSIONS}")

    file.seek(0)
    if lower_name.endswith(".csv"):
        try:
            return pd.read_csv(file, encoding="utf-8-sig")
        except UnicodeDecodeError:
            file.seek(0)
            return pd.read_csv(file, encoding="latin-1")

    engine = "xlrd" if lower_name.endswith(".xls") else "openpyxl"
    return pd.read_excel(file, sheet_name=sheet_name, engine=engine)


def quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Build a per-column data quality summary."""
    return pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "non_null": df.notna().sum(),
            "missing_count": df.isna().sum(),
            "missing_%": (df.isna().mean() * 100).round(2),
            "unique": df.nunique(dropna=True),
        }
    )


def normalize_text_and_types(df: pd.DataFrame) -> pd.DataFrame:
    """Trim strings, unify casing, map unknown markers to NaN, and auto-detect numbers."""
    result = df.copy()
    for col in get_text_columns(result):
        series = result[col].map(lambda v: v.strip() if isinstance(v, str) else v)
        marker_mask = (
            series.notna()
            & series.astype(str).str.strip().str.lower().isin(UNKNOWN_MARKERS)
        )
        series = series.mask(marker_mask, np.nan)

        non_null = series.dropna().astype(str)
        if not non_null.empty:
            canonical_map = (
                non_null.groupby(non_null.str.lower())
                .agg(lambda grp: grp.value_counts().index[0])
                .to_dict()
            )
            series = series.map(
                lambda v: canonical_map.get(str(v).lower(), v) if pd.notna(v) else np.nan
            )
            numeric_candidate = pd.to_numeric(series, errors="coerce")
            if numeric_candidate.notna().sum() >= 0.95 * len(non_null):
                series = numeric_candidate
        result[col] = series
    return result


def deduplicate_rows(
    df: pd.DataFrame,
    subset: list[str] | None = None,
    keep: str = "first",
) -> pd.DataFrame:
    """Drop duplicate rows across all columns or a subset.

    Supports keep='first', 'last', or 'most_complete' (fewest NaNs per group).
    """
    if keep == "most_complete":
        completeness_col = "_completeness_score"
        while completeness_col in df.columns:
            completeness_col += "_"
        return (
            df.assign(**{completeness_col: df.notna().sum(axis=1)})
            .sort_values(completeness_col, ascending=False, kind="mergesort")
            .drop_duplicates(subset=subset, keep="first")
            .drop(columns=completeness_col)
            .sort_index()
            .reset_index(drop=True)
        )
    return df.drop_duplicates(subset=subset, keep=keep).reset_index(drop=True)


def drop_columns(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Safely drop selected columns."""
    return df.drop(columns=cols, errors="ignore").copy()


def standardize_text_col(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Strip whitespace and convert strings to Title Case while preserving NaN."""
    result = df.copy()
    result[col] = result[col].map(
        lambda v: v.strip().title() if isinstance(v, str) else v
    )
    return result


def strip_prefix_col(df: pd.DataFrame, col: str, prefix: str) -> pd.DataFrame:
    """Remove a literal prefix from text values while preserving NaN."""
    result = df.copy()
    if not prefix:
        return result
    result[col] = result[col].map(
        lambda v: v.replace(prefix, "").strip() if isinstance(v, str) else v
    )
    return result


def replace_value_col(
    df: pd.DataFrame,
    col: str,
    old_val: str,
    new_val: str = "",
    to_nan: bool = False,
) -> pd.DataFrame:
    """Replace an exact value in a column, handling numeric parsing safely."""
    result = df.copy()
    is_num = (
        pd.api.types.is_numeric_dtype(result[col])
        and not pd.api.types.is_bool_dtype(result[col])
    )

    if is_num:
        try:
            old_target: Any = float(old_val)
        except ValueError as exc:
            raise ValueError(
                f"Column '{col}' is numeric; value to replace must be a number."
            ) from exc
        if to_nan:
            new_target: Any = np.nan
        else:
            try:
                new_target = float(new_val)
            except ValueError as exc:
                raise ValueError(
                    f"Column '{col}' is numeric; new value must be a number."
                ) from exc
    else:
        old_target = old_val
        new_target = np.nan if to_nan else new_val

    result[col] = result[col].replace(old_target, new_target)
    return result


def to_numeric_clean(series: pd.Series) -> pd.Series:
    """Strip currency/formatting symbols and convert to numeric while preserving NaN."""
    cleaned = series.map(
        lambda v: re.sub(r"[^0-9.\-]", "", v) if isinstance(v, str) else v
    )
    cleaned = cleaned.replace("", np.nan)
    return pd.to_numeric(cleaned, errors="coerce")


def convert_dtype(df: pd.DataFrame, col: str, target_type: str) -> pd.DataFrame:
    """Convert a column to number, text, or datetime."""
    result = df.copy()
    if target_type == "number":
        result[col] = to_numeric_clean(result[col])
    elif target_type == "datetime":
        result[col] = pd.to_datetime(result[col], errors="coerce")
    elif target_type == "text":
        result[col] = result[col].astype("string")
    else:
        raise ValueError(f"Unsupported target type: {target_type}")
    return result


def iqr_bounds(
    series: pd.Series, multiplier: float = 1.5
) -> tuple[float | None, float | None, float | None]:
    """Compute IQR lower bound, upper bound, and IQR value for a numeric series."""
    valid = series.dropna()
    if valid.empty:
        return None, None, None
    q1, q3 = valid.quantile([0.25, 0.75])
    iqr = float(q3 - q1)
    return float(q1 - multiplier * iqr), float(q3 + multiplier * iqr), iqr


def outlier_mask_iqr(series: pd.Series, multiplier: float = 1.5) -> pd.Series:
    """Return a boolean mask flagging values outside [Q1 - k*IQR, Q3 + k*IQR]."""
    lower, upper, _ = iqr_bounds(series, multiplier=multiplier)
    if lower is None or upper is None:
        return pd.Series(False, index=series.index)
    return ((series < lower) | (series > upper)).fillna(False)


def clip_series(df: pd.DataFrame, col: str, lower: float, upper: float) -> pd.DataFrame:
    """Clip a numeric column between lower and upper bounds."""
    if lower > upper:
        raise ValueError("Minimum value cannot be greater than maximum value.")
    result = df.copy()
    result[col] = result[col].clip(lower=lower, upper=upper)
    return result


def cap_outliers_iqr(
    df: pd.DataFrame, col: str, multiplier: float = 1.5
) -> tuple[pd.DataFrame, int]:
    """Winsorize a numeric column to its IQR bounds and return (df, capped_count)."""
    lower, upper, _ = iqr_bounds(df[col], multiplier=multiplier)
    if lower is None or upper is None:
        return df.copy(), 0
    mask = outlier_mask_iqr(df[col], multiplier=multiplier)
    result = df.copy()
    result[col] = result[col].clip(lower=lower, upper=upper)
    return result, int(mask.sum())


def filter_numeric_range(
    df: pd.DataFrame,
    col: str,
    min_val: float,
    max_val: float,
    keep_na: bool = True,
) -> pd.DataFrame:
    """Filter rows where a numeric column falls inside [min_val, max_val]."""
    if min_val > max_val:
        raise ValueError("Minimum bound cannot be greater than maximum bound.")
    in_range = df[col].between(min_val, max_val)
    mask = (df[col].isna() | in_range) if keep_na else in_range.fillna(False)
    return df[mask].reset_index(drop=True)


def fill_missing(
    df: pd.DataFrame,
    cols: list[str],
    strategy: str,
    custom_value: str | None = None,
) -> pd.DataFrame:
    """Apply a missing-value handling strategy to selected columns."""
    result = df.copy()
    if strategy == "Drop rows":
        return result.dropna(subset=cols).reset_index(drop=True)

    for col in cols:
        is_num = (
            pd.api.types.is_numeric_dtype(result[col])
            and not pd.api.types.is_bool_dtype(result[col])
        )
        fill_val: Any = None

        if strategy == "Mean" and is_num and result[col].notna().any():
            fill_val = float(result[col].mean())
        elif strategy == "Median" and is_num and result[col].notna().any():
            fill_val = float(result[col].median())
        elif strategy == "Mode" and result[col].notna().any():
            mode_vals = result[col].mode()
            if not mode_vals.empty:
                fill_val = mode_vals.iloc[0]
        elif strategy == "Unknown" and not is_num:
            fill_val = "Unknown"
        elif strategy == "Custom Value" and custom_value is not None and custom_value != "":
            if is_num:
                try:
                    fill_val = float(custom_value)
                except ValueError as exc:
                    raise ValueError(
                        f"Custom value for numeric column '{col}' must be a valid number."
                    ) from exc
            else:
                fill_val = custom_value

        if fill_val is not None:
            result[col] = result[col].fillna(fill_val)
    return result


def descriptive_stats(df: pd.DataFrame, num_cols: list[str]) -> pd.DataFrame:
    """Compute descriptive statistics and IQR outlier counts for numeric columns."""
    rows: list[dict[str, Any]] = []
    for col in num_cols:
        series = df[col].dropna()
        if series.empty:
            rows.append(
                {
                    "Column": col,
                    "Count": 0,
                    "Mean": np.nan,
                    "Median": np.nan,
                    "Mode": np.nan,
                    "Std": np.nan,
                    "Min": np.nan,
                    "Max": np.nan,
                    "IQR_Lower": np.nan,
                    "IQR_Upper": np.nan,
                    "IQR_Outliers": 0,
                }
            )
            continue
        lower, upper, _ = iqr_bounds(series)
        outliers = int(((series < lower) | (series > upper)).sum()) if lower is not None else 0
        mode_vals = series.mode()
        rows.append(
            {
                "Column": col,
                "Count": int(series.count()),
                "Mean": round(float(series.mean()), 4),
                "Median": round(float(series.median()), 4),
                "Mode": round(float(mode_vals.iloc[0]), 4) if not mode_vals.empty else np.nan,
                "Std": round(float(series.std()), 4) if len(series) > 1 else 0.0,
                "Min": round(float(series.min()), 4),
                "Max": round(float(series.max()), 4),
                "IQR_Lower": round(float(lower), 4) if lower is not None else np.nan,
                "IQR_Upper": round(float(upper), 4) if upper is not None else np.nan,
                "IQR_Outliers": outliers,
            }
        )
    return pd.DataFrame(rows)


def preprocess_data(
    df: pd.DataFrame,
    label_cols: list[str],
    ordinal_cfg: dict[str, dict[str, int]],
    onehot_cols: list[str],
    std_cols: list[str],
    mm_cols: list[str],
    drop_first: bool = False,
    keep_original: bool = True,
) -> pd.DataFrame:
    """Apply user-configured encoding and scaling while preserving NaN values."""
    result = df.copy()

    # Fit LabelEncoder on non-null rows only so NaN is never turned into a "nan" class
    for col in label_cols:
        mask = result[col].notna()
        encoded = pd.Series(pd.NA, index=result.index, dtype="Int64")
        if mask.any():
            encoder = LabelEncoder()
            encoded.loc[mask] = encoder.fit_transform(result.loc[mask, col].astype(str))
        target_col = f"{col}_label" if keep_original else col
        result[target_col] = encoded

    # Explicit Ordinal Encoding preserving user-defined chronological/rank order
    for col, mapping in ordinal_cfg.items():
        mapped = result[col].map(
            lambda v: mapping.get(str(v), pd.NA) if pd.notna(v) else pd.NA
        )
        target_col = f"{col}_ordinal" if keep_original else col
        result[target_col] = pd.Series(mapped, index=result.index, dtype="Int64")

    # StandardScaler (preserves NaN in scikit-learn)
    for col in std_cols:
        if result[col].notna().any():
            scaled = StandardScaler().fit_transform(result[[col]]).ravel()
            target_col = f"{col}_std" if keep_original else col
            result[target_col] = scaled

    # MinMaxScaler (preserves NaN in scikit-learn)
    for col in mm_cols:
        if result[col].notna().any():
            scaled = MinMaxScaler().fit_transform(result[[col]]).ravel()
            target_col = f"{col}_minmax" if keep_original else col
            result[target_col] = scaled

    # One-Hot Encoding
    if onehot_cols:
        result = pd.get_dummies(
            result,
            columns=onehot_cols,
            drop_first=drop_first,
            dtype=int,
        )
    return result


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize DataFrame to UTF-8 BOM CSV bytes (Excel-friendly for Arabic text)."""
    return df.to_csv(index=False).encode("utf-8-sig")


def to_excel_bytes(df: pd.DataFrame) -> bytes:
    """Export cleaned data, quality summary, and statistics into a multi-sheet .xlsx."""
    num_cols, _ = get_column_types(df)
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Cleaned_Data", index=False)
        quality_report(df).reset_index(names="Column").to_excel(
            writer, sheet_name="Data_Quality", index=False
        )
        if num_cols:
            descriptive_stats(df, num_cols).to_excel(
                writer, sheet_name="Statistics_IQR", index=False
            )
    return buffer.getvalue()


def to_pdf_report_bytes(df: pd.DataFrame) -> bytes:
    """Generate a paginated PDF analysis report using matplotlib PdfPages."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    num_cols, cat_cols = get_column_types(df)
    buffer = io.BytesIO()
    with PdfPages(buffer) as pdf:
        fig, ax = plt.subplots(figsize=(11.7, 8.3))
        ax.axis("off")
        summary_lines = [
            "Automated Data Analysis Report",
            "",
            f"Total Rows: {len(df):,}",
            f"Total Columns: {df.shape[1]:,}",
            f"Numeric Columns: {len(num_cols)}",
            f"Categorical / Other Columns: {len(cat_cols)}",
            f"Total Missing Cells: {int(df.isna().sum().sum()):,}",
            f"Exact Duplicate Rows: {int(df.duplicated().sum()):,}",
        ]
        ax.text(
            0.08,
            0.85,
            "\n".join(summary_lines),
            va="top",
            fontsize=14,
            family="sans-serif",
            linespacing=1.7,
        )
        pdf.savefig(fig, bbox_inches="tight")
        plt.close(fig)

        tables: list[tuple[str, pd.DataFrame]] = [
            ("Data Quality Report", quality_report(df)),
        ]
        if num_cols:
            tables.append(
                (
                    "Descriptive Statistics & IQR Outliers",
                    descriptive_stats(df, num_cols).set_index("Column"),
                )
            )
        else:
            tables.append(("Categorical Summary", df.describe(include="all").T.astype(str)))

        for title, table_df in tables:
            if table_df.empty:
                continue
            for start in range(0, len(table_df), 25):
                part = table_df.iloc[start : start + 25]
                fig, ax = plt.subplots(figsize=(11.7, 8.3))
                ax.axis("off")
                ax.set_title(
                    f"{title} ({len(df):,} rows)", fontsize=13, fontweight="bold", pad=12
                )
                tbl = ax.table(
                    cellText=part.astype(str).values,
                    rowLabels=[str(idx)[:28] for idx in part.index],
                    colLabels=[str(c)[:18] for c in part.columns],
                    loc="center",
                    cellLoc="center",
                )
                tbl.auto_set_font_size(False)
                tbl.set_fontsize(7.5)
                tbl.scale(1.0, 1.3)
                pdf.savefig(fig, bbox_inches="tight")
                plt.close(fig)
    return buffer.getvalue()