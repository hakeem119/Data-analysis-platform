"""Dynamic Data Analysis & Visualization Platform (Streamlit + Plotly).

Preserves the 7-section sidebar workflow and operates dynamically on any
uploaded CSV or Excel dataset without hardcoded column names.
"""

from __future__ import annotations

import os

import pandas as pd
import plotly.express as px
import streamlit as st

import core

SECTIONS: list[str] = [
    "Dashboard",
    "Data Explorer",
    "Data Cleaning",
    "EDA",
    "Visualization",
    "Preprocessing",
    "Export",
]

st.set_page_config(page_title="Data Analysis Platform", layout="wide")

uploaded = st.sidebar.file_uploader("Upload CSV / Excel", type=["csv", "xlsx", "xls"])
page = st.sidebar.radio("Section", SECTIONS)

if not uploaded:
    st.info("Upload a dataset to start.")
    st.stop()

if uploaded.size > core.MAX_FILE_BYTES:
    st.error("Uploaded file exceeds the 200 MB limit.")
    st.stop()

upload_uid = getattr(uploaded, "file_id", f"{uploaded.name}_{uploaded.size}")
is_csv = uploaded.name.lower().endswith(".csv")

try:
    if is_csv:
        sheet: str | int = 0
    else:
        if st.session_state.get("sheet_file_id") != upload_uid:
            st.session_state.sheet_names = core.get_excel_sheets(uploaded)
            st.session_state.sheet_file_id = upload_uid
        sheet = st.sidebar.selectbox("Sheet", st.session_state.sheet_names)

    file_key = (upload_uid, sheet)
    if st.session_state.get("key") != file_key:
        loaded_df = core.load_data(uploaded, uploaded.name, sheet)
        st.session_state.df = loaded_df
        st.session_state.original = loaded_df.copy()
        st.session_state.key = file_key
        st.session_state.df_version = 0
        st.session_state.pop("excel_cache", None)
        st.session_state.pop("pdf_cache", None)
except Exception:
    st.error("Could not read this file. Verify that it is a valid CSV, XLSX, or XLS dataset.")
    st.stop()

df: pd.DataFrame = st.session_state.df
if df.empty:
    st.warning("This sheet is empty.")
    st.stop()

num_cols, cat_cols = core.get_column_types(df)
file_stem = core.sanitize_filename(os.path.splitext(uploaded.name)[0], fallback="dataset")


def save_state(new_df: pd.DataFrame) -> None:
    st.session_state.df = new_df
    st.session_state.df_version = st.session_state.get("df_version", 0) + 1
    st.rerun()


def run_transform(fn, *args, **kwargs) -> None:
    """Execute a DataFrame transform cleanly without swallowing Streamlit control flow."""
    try:
        updated = fn(*args, **kwargs)
    except ValueError as exc:
        st.warning(str(exc))
        return
    except Exception:
        st.error("Operation failed. Check column types and input values.")
        return
    save_state(updated)


st.title(page)

# 1. DASHBOARD
if page == "Dashboard":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{len(df):,}")
    c2.metric("Columns", f"{df.shape[1]:,}")
    c3.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
    c4.metric("Exact duplicates", f"{int(df.duplicated().sum()):,}")

    st.subheader("Data Quality Report")
    st.dataframe(core.quality_report(df), use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.markdown(f"**Numerical columns ({len(num_cols)}):**")
        st.write(num_cols if num_cols else "None")
    with right:
        st.markdown(f"**Categorical / Other columns ({len(cat_cols)}):**")
        st.write(cat_cols if cat_cols else "None")

# 2. DATA EXPLORER
elif page == "Data Explorer":
    filter_col = st.selectbox("Filter column", df.columns)
    if filter_col in num_cols and df[filter_col].notna().any():
        lo, hi = float(df[filter_col].min()), float(df[filter_col].max())
        if lo < hi:
            selected_range = st.slider("Range", lo, hi, (lo, hi))
            view = df[df[filter_col].between(*selected_range)]
        else:
            st.caption(f"All non-null values equal {lo}.")
            view = df
    elif pd.api.types.is_datetime64_any_dtype(df[filter_col]) and df[filter_col].notna().any():
        min_dt = df[filter_col].min().date()
        max_dt = df[filter_col].max().date()
        if min_dt < max_dt:
            dt_range = st.date_input("Date range", (min_dt, max_dt))
            if len(dt_range) == 2:
                view = df[df[filter_col].dt.date.between(dt_range[0], dt_range[1])]
            else:
                view = df
        else:
            view = df
    else:
        unique_vals = df[filter_col].dropna().unique()
        picked = st.multiselect("Values", unique_vals)
        view = df[df[filter_col].isin(picked)] if picked else df

    st.caption(f"Showing {len(view):,} of {len(df):,} rows.")
    if view.empty:
        st.warning("No rows match the current filter.")
    else:
        st.subheader("First 10 rows")
        st.dataframe(view.head(10), use_container_width=True)
        st.subheader("Last 10 rows")
        st.dataframe(view.tail(10), use_container_width=True)
        st.subheader("Descriptive Statistics")
        st.dataframe(view.describe(include="all").astype(str), use_container_width=True)

        if st.checkbox("Show Unique Values of Categorical Columns"):
            for col in core.get_text_columns(view):
                vals = view[col].dropna().unique()
                preview = vals[:30]
                suffix = f" ... (+{len(vals) - 30} more)" if len(vals) > 30 else ""
                st.write(f"**{col}** ({len(vals)} unique): {list(preview)}{suffix}")

# 3. DATA CLEANING
elif page == "Data Cleaning":
    st.subheader("Data Quality Summary")
    st.dataframe(core.quality_report(df), use_container_width=True)

    if st.button("Normalize all text + unknown markers + auto-detect numbers"):
        run_transform(core.normalize_text_and_types, df)

    st.divider()
    st.subheader("Duplicates & Columns")
    dup_col = st.selectbox("Check duplicates by:", ["All Columns"] + list(df.columns))
    dup_subset = None if dup_col == "All Columns" else [dup_col]
    dup_count = int(df.duplicated(subset=dup_subset).sum())
    dup_keep = st.selectbox(
        "When dropping duplicates, keep:",
        ["most_complete", "first", "last"],
        format_func=lambda k: {
            "most_complete": "Most complete row (fewest NaNs)",
            "first": "First occurrence",
            "last": "Last occurrence",
        }[k],
    )
    st.write(f"Detected duplicate rows: **{dup_count:,}**")
    if st.button("Drop Duplicate Rows", disabled=(dup_count == 0)):
        run_transform(core.deduplicate_rows, df, subset=dup_subset, keep=dup_keep)

    cols_to_drop = st.multiselect("Select columns to drop:", df.columns)
    if st.button("Drop Selected Columns") and cols_to_drop:
        run_transform(core.drop_columns, df, cols_to_drop)

    st.divider()
    st.subheader("Handle Missing Values")
    missing_cols = df.columns[df.isna().any()].tolist()
    if missing_cols:
        target_cols = st.multiselect("Columns with missing values:", missing_cols)
        if target_cols:
            st.dataframe(
                df[target_cols].isna().sum().rename("missing_count"),
                use_container_width=True,
            )
        strategy = st.selectbox(
            "Strategy:",
            ["Median", "Mean", "Mode", "Unknown", "Custom Value", "Drop rows"],
        )
        custom_val: str | None = None
        if strategy == "Custom Value":
            custom_val = st.text_input("Enter custom replacement value:")
        elif target_cols and len(target_cols) == 1:
            col_s = df[target_cols[0]]
            is_num = target_cols[0] in num_cols
            if strategy == "Mean" and is_num and col_s.notna().any():
                st.caption(f"Preview Mean: **{col_s.mean():.4f}**")
            elif strategy == "Median" and is_num and col_s.notna().any():
                st.caption(f"Preview Median: **{col_s.median():.4f}**")
            elif strategy == "Mode" and col_s.notna().any():
                st.caption(f"Preview Mode: **{col_s.mode().iloc[0]}**")
            elif strategy == "Unknown" and is_num:
                st.warning("'Unknown' applies only to non-numeric columns.")

        if st.button("Apply Missing Value Strategy") and target_cols:
            run_transform(core.fill_missing, df, target_cols, strategy, custom_value=custom_val)
    else:
        st.success("No missing values remain in the dataset.")

    st.divider()
    st.subheader("Column-by-Column Cleaning & Value Operations")
    clean_col = st.selectbox("Select column to clean:", df.columns)
    st.dataframe(
        df[clean_col].value_counts(dropna=False).head(20).rename("count"),
        use_container_width=True,
    )
    operation = st.selectbox(
        "Select cleaning operation:",
        [
            "Standardize Text (Strip & Title Case)",
            "Strip Prefix from Text",
            "Replace Specific Value",
            "Convert Column to Numeric",
            "Convert Column to Text",
            "Convert Column to Datetime",
            "Clip Numeric Values (Min / Max)",
            "Filter Rows by Numeric Range",
        ],
    )

    if operation == "Standardize Text (Strip & Title Case)":
        if st.button("Apply Text Standardization"):
            run_transform(core.standardize_text_col, df, clean_col)

    elif operation == "Strip Prefix from Text":
        prefix_text = st.text_input("Prefix to remove:", value="")
        if st.button("Apply Prefix Removal"):
            run_transform(core.strip_prefix_col, df, clean_col, prefix_text)

    elif operation == "Replace Specific Value":
        old_val = st.text_input("Value to replace:")
        replace_with_nan = st.checkbox("Replace with NaN")
        new_val = "" if replace_with_nan else st.text_input("New value:")
        if st.button("Apply Value Replacement", disabled=(old_val == "")):
            run_transform(
                core.replace_value_col,
                df,
                clean_col,
                old_val,
                new_val,
                to_nan=replace_with_nan,
            )

    elif operation == "Convert Column to Numeric":
        st.caption("Strips symbols such as '$', commas, and whitespace before converting.")
        if st.button("Convert to Numeric"):
            run_transform(core.convert_dtype, df, clean_col, "number")

    elif operation == "Convert Column to Text":
        if st.button("Convert to Text"):
            run_transform(core.convert_dtype, df, clean_col, "text")

    elif operation == "Convert Column to Datetime":
        if st.button("Convert to Datetime"):
            run_transform(core.convert_dtype, df, clean_col, "datetime")

    elif operation == "Clip Numeric Values (Min / Max)":
        if clean_col in num_cols and df[clean_col].notna().any():
            cmin, cmax = float(df[clean_col].min()), float(df[clean_col].max())
            lower_clip = st.number_input("Minimum value:", value=cmin)
            upper_clip = st.number_input("Maximum value:", value=cmax)
            if st.button("Apply Clip"):
                run_transform(core.clip_series, df, clean_col, lower_clip, upper_clip)
        else:
            st.warning("Selected column must be numeric with non-null values.")

    elif operation == "Filter Rows by Numeric Range":
        if clean_col in num_cols and df[clean_col].notna().any():
            cmin, cmax = float(df[clean_col].min()), float(df[clean_col].max())
            min_valid = st.number_input("Keep rows >= :", value=cmin)
            max_valid = st.number_input("Keep rows <= :", value=cmax)
            keep_na = st.checkbox("Keep NaN rows", value=True)
            if st.button("Apply Range Filter"):
                run_transform(core.filter_numeric_range, df, clean_col, min_valid, max_valid, keep_na=keep_na)
        else:
            st.warning("Selected column must be numeric with non-null values.")

    if num_cols:
        st.divider()
        st.subheader("IQR Outlier Detection & Treatment")
        out_col = st.selectbox("Select numeric column for IQR check:", num_cols)
        iqr_mult = st.number_input("IQR multiplier (k):", min_value=0.5, max_value=5.0, value=1.5, step=0.5)
        lower_b, upper_b, iqr_val = core.iqr_bounds(df[out_col], multiplier=iqr_mult)
        mask = core.outlier_mask_iqr(df[out_col], multiplier=iqr_mult)
        if lower_b is not None and upper_b is not None:
            st.write(
                f"IQR = **{iqr_val:.2f}** | Valid bounds: **[{lower_b:.2f}, {upper_b:.2f}]** "
                f"| Detected outliers: **{int(mask.sum()):,}**"
            )
        if mask.any():
            st.dataframe(df[mask].head(100), use_container_width=True)
        b1, b2 = st.columns(2)
        with b1:
            if st.button("Cap outliers (IQR Winsorize)", disabled=(not mask.any())):
                capped_df, _ = core.cap_outliers_iqr(df, out_col, multiplier=iqr_mult)
                save_state(capped_df)
        with b2:
            if st.button("Remove outlier rows", disabled=(not mask.any())):
                save_state(df[~mask].reset_index(drop=True))

    st.divider()
    if st.button("Reset to original dataset"):
        save_state(st.session_state.original.copy())

# 4. EDA
elif page == "EDA":
    if num_cols:
        st.subheader("Descriptive Statistics & IQR Outliers")
        st.dataframe(core.descriptive_stats(df, num_cols), use_container_width=True)

        st.subheader("Correlation Matrix")
        st.dataframe(df[num_cols].corr().round(3), use_container_width=True)

    st.subheader("Frequency Distribution")
    freq_col = st.selectbox("Frequency of column:", df.columns)
    top_n = st.slider("Top N values", min_value=5, max_value=100, value=25)
    freq_series = df[freq_col].dropna()
    if freq_col in cat_cols and st.checkbox("Split multi-select values by ';'"):
        freq_series = freq_series.astype(str).str.split(";").explode().str.strip()
    st.dataframe(freq_series.value_counts().head(top_n).rename("count"), use_container_width=True)

    st.subheader("Group-By & Aggregation")
    grp_col = st.selectbox("Group by:", df.columns)
    if num_cols:
        val_col = st.selectbox("Aggregate value column:", num_cols)
        aggs = st.multiselect(
            "Aggregations:",
            ["count", "mean", "median", "sum", "min", "max", "std"],
            default=["count", "mean", "median"],
        )
        if aggs and grp_col != val_col:
            st.dataframe(df.groupby(grp_col, observed=True)[val_col].agg(aggs), use_container_width=True)

    st.subheader("Relationship Analysis (Column A vs Column B)")
    col_a = st.selectbox("Column A:", df.columns)
    col_b = st.selectbox("Column B:", df.columns, index=min(1, df.shape[1] - 1))
    if col_a != col_b:
        a_num, b_num = col_a in num_cols, col_b in num_cols
        if a_num and b_num:
            corr_val = df[col_a].corr(df[col_b])
            st.metric("Pearson Correlation (r)", f"{corr_val:.4f}" if pd.notna(corr_val) else "N/A")
        elif a_num or b_num:
            c_col, n_col = (col_b, col_a) if a_num else (col_a, col_b)
            st.dataframe(
                df.groupby(c_col, observed=True)[n_col].agg(["count", "mean", "median", "std"]),
                use_container_width=True,
            )
        else:
            st.dataframe(pd.crosstab(df[col_a], df[col_b]).iloc[:30, :30], use_container_width=True)

# 5. VISUALIZATION (PLOTLY)
elif page == "Visualization":
    viz_data = df
    filter_col = st.selectbox("Filter charts by column:", ["None"] + list(df.columns))
    if filter_col != "None":
        if filter_col in num_cols and df[filter_col].notna().any():
            flo, fhi = float(df[filter_col].min()), float(df[filter_col].max())
            if flo < fhi:
                frange = st.slider("Filter range:", flo, fhi, (flo, fhi), key="viz_range")
                viz_data = df[df[filter_col].between(*frange)]
        else:
            picked = st.multiselect(
                f"Select {filter_col} values:",
                df[filter_col].dropna().unique(),
                key="viz_filter_vals",
            )
            if picked:
                viz_data = df[df[filter_col].isin(picked)]

    st.caption(f"Plotting {len(viz_data):,} rows.")
    if viz_data.empty:
        st.warning("No data available with the current filter.")
        st.stop()

    chart_type = st.selectbox(
        "Chart Type:",
        [
            "Histogram",
            "Bar Chart",
            "Pie Chart",
            "Box Plot",
            "Scatter Plot",
            "Line Chart",
            "Correlation Heatmap",
        ],
    )

    needs_num = chart_type in ("Histogram", "Box Plot", "Scatter Plot", "Line Chart")
    if (needs_num or chart_type == "Correlation Heatmap") and not num_cols:
        st.warning("No numeric columns available for this chart.")
        st.stop()

    fig = None
    if chart_type == "Histogram":
        y_col = st.selectbox("Numeric column:", num_cols)
        bins = st.slider("Bins:", 5, 100, 30)
        color_opt = st.selectbox("Color / Group by (optional):", ["None"] + cat_cols)
        clean_v = viz_data.dropna(subset=[y_col])
        if clean_v.empty:
            st.warning("Selected column contains no valid values.")
            st.stop()
        fig = px.histogram(
            clean_v,
            x=y_col,
            nbins=bins,
            color=None if color_opt == "None" else color_opt,
            title=f"Histogram of {y_col}",
        )

    elif chart_type == "Bar Chart":
        bar_mode = st.radio("Bar mode:", ["Frequency Counts", "Grouped Aggregation"], horizontal=True)
        if bar_mode == "Frequency Counts":
            b_col = st.selectbox("Category / Column:", viz_data.columns)
            top_n = st.slider("Top N categories:", 3, 30, 10)
            s = viz_data[b_col].dropna().astype(str)
            if b_col in cat_cols and st.checkbox("Split multi-select values by ';'"):
                s = s.str.split(";").explode().str.strip()
            if s.empty:
                st.warning("No data to plot.")
                st.stop()
            counts = s.value_counts().head(top_n).reset_index()
            counts.columns = [b_col, "Count"]
            fig = px.bar(counts, x=b_col, y="Count", text="Count", title=f"Top {top_n} Values in {b_col}")
        else:
            if not num_cols:
                st.warning("No numeric column available for aggregation.")
                st.stop()
            x_col = st.selectbox("Group by (X):", viz_data.columns)
            y_col = st.selectbox("Numeric column (Y):", num_cols)
            agg_fn = st.selectbox("Aggregation:", ["mean", "median", "sum"])
            top_n = st.slider("Top N groups:", 3, 30, 10)
            grouped = (
                viz_data.groupby(x_col, observed=True)[y_col]
                .agg(agg_fn)
                .dropna()
                .sort_values(ascending=False)
                .head(top_n)
                .reset_index()
            )
            if grouped.empty:
                st.warning("No data available for this grouping.")
                st.stop()
            fig = px.bar(
                grouped,
                x=x_col,
                y=y_col,
                title=f"{agg_fn.title()} of {y_col} by {x_col}",
            )

    elif chart_type == "Pie Chart":
        p_col = st.selectbox("Category / Column:", viz_data.columns)
        top_n = st.slider("Top N slices:", 2, 15, 6)
        donut = st.checkbox("Donut style", value=False)
        s = viz_data[p_col].dropna().astype(str)
        if p_col in cat_cols and st.checkbox("Split multi-select values by ';'"):
            s = s.str.split(";").explode().str.strip()
        if s.empty:
            st.warning("No data to plot.")
            st.stop()
        counts = s.value_counts().head(top_n).reset_index()
        counts.columns = [p_col, "Count"]
        fig = px.pie(
            counts,
            names=p_col,
            values="Count",
            hole=0.4 if donut else 0.0,
            title=f"{'Donut' if donut else 'Pie'} Chart of {p_col} (Top {top_n})",
        )

    elif chart_type == "Box Plot":
        y_col = st.selectbox("Numeric column (Y):", num_cols)
        x_opt = st.selectbox("Group by category (optional):", ["None"] + cat_cols)
        clean_v = viz_data.dropna(subset=[y_col])
        if clean_v.empty:
            st.warning("Selected column contains no valid values.")
            st.stop()
        if x_opt != "None":
            top_cats = clean_v[x_opt].value_counts().head(12).index
            clean_v = clean_v[clean_v[x_opt].isin(top_cats)]
        fig = px.box(
            clean_v,
            x=None if x_opt == "None" else x_opt,
            y=y_col,
            title=f"Box Plot of {y_col}" + (f" by {x_opt}" if x_opt != "None" else ""),
        )

    elif chart_type == "Scatter Plot":
        x_col = st.selectbox("X-axis (numeric):", num_cols, index=0)
        y_col = st.selectbox("Y-axis (numeric):", num_cols, index=min(1, len(num_cols) - 1))
        color_opt = st.selectbox("Color by (optional):", ["None"] + cat_cols)
        clean_v = viz_data.dropna(subset=[x_col, y_col])
        if clean_v.empty:
            st.warning("No valid pairs to plot.")
            st.stop()
        if len(clean_v) > core.SCATTER_SAMPLE_LIMIT:
            st.caption(f"Showing a random sample of {core.SCATTER_SAMPLE_LIMIT:,} rows for smooth rendering.")
            clean_v = clean_v.sample(core.SCATTER_SAMPLE_LIMIT, random_state=42)
        fig = px.scatter(
            clean_v,
            x=x_col,
            y=y_col,
            color=None if color_opt == "None" else color_opt,
            title=f"Scatter Plot: {x_col} vs {y_col}",
        )

    elif chart_type == "Line Chart":
        x_col = st.selectbox("X-axis column:", viz_data.columns)
        y_col = st.selectbox("Y-axis (numeric):", num_cols)
        agg_fn = st.selectbox("Aggregation:", ["mean", "median", "sum"])
        n_uniq = viz_data[x_col].nunique(dropna=True)
        if n_uniq > 100:
            st.warning(f"'{x_col}' has {n_uniq:,} unique values; line chart may look dense.")
        grouped = (
            viz_data.groupby(x_col, observed=True)[y_col]
            .agg(agg_fn)
            .dropna()
            .sort_index()
            .reset_index()
        )
        if grouped.empty:
            st.warning("No data available to plot.")
            st.stop()
        fig = px.line(
            grouped,
            x=x_col,
            y=y_col,
            markers=True,
            title=f"Line Chart: {agg_fn.title()} of {y_col} by {x_col}",
        )

    elif chart_type == "Correlation Heatmap":
        selected_num = st.multiselect(
            "Select numeric columns:",
            num_cols,
            default=num_cols[: min(10, len(num_cols))],
        )
        if len(selected_num) < 2:
            st.warning("Please select at least 2 numeric columns.")
            st.stop()
        corr_matrix = viz_data[selected_num].corr().round(2)
        fig = px.imshow(
            corr_matrix,
            text_auto=True,
            zmin=-1,
            zmax=1,
            color_continuous_scale="RdBu_r",
            title="Correlation Matrix",
        )

    if fig is not None:
        fig.update_layout(template="plotly_dark", height=520)
        st.plotly_chart(fig, use_container_width=True)

        d1, d2 = st.columns(2)
        with d1:
            html_bytes = fig.to_html(include_plotlyjs=True, full_html=True).encode("utf-8")
            st.download_button(
                "Download Chart (Interactive HTML)",
                data=html_bytes,
                file_name=f"{file_stem}_{core.sanitize_filename(chart_type)}.html",
                mime="text/html",
            )
        with d2:
            try:
                png_bytes = fig.to_image(format="png", scale=2)
                st.download_button(
                    "Download Chart (PNG)",
                    data=png_bytes,
                    file_name=f"{file_stem}_{core.sanitize_filename(chart_type)}.png",
                    mime="image/png",
                )
            except Exception:
                st.caption("PNG export requires kaleido (`pip install kaleido`). Interactive HTML is ready above.")

# 6. PREPROCESSING
elif page == "Preprocessing":
    st.caption("Tip: Handle missing values in the 'Data Cleaning' section first. Encoding and scaling preserve NaN safely.")
    keep_orig = st.checkbox("Keep original columns (create new _label / _ordinal / _std / _minmax columns)", value=True)

    label_cols = st.multiselect("Label Encoding (preserves NaN):", cat_cols)

    ordinal_cfg: dict[str, dict[str, int]] = {}
    ord_candidates = [c for c in cat_cols if c not in label_cols and df[c].nunique(dropna=True) <= 30]
    ord_cols = st.multiselect("Ordinal Encoding (manual order, max 30 unique):", ord_candidates)
    for ocol in ord_cols:
        uniq_vals = [str(v) for v in df[ocol].dropna().unique()]
        order_text = st.text_input(
            f"Order for '{ocol}' (comma-separated, lowest to highest):",
            value=", ".join(uniq_vals),
            key=f"ord_{ocol}",
        )
        ordered_items = [item.strip() for item in order_text.split(",") if item.strip()]
        ordinal_cfg[ocol] = {val: idx for idx, val in enumerate(ordered_items)}
        unmapped = sorted(set(uniq_vals) - set(ordinal_cfg[ocol].keys()))
        if unmapped:
            st.warning(f"Unmapped values in '{ocol}' (will become NaN): {unmapped}")

    oh_candidates = [
        c for c in cat_cols
        if c not in label_cols and c not in ord_cols and df[c].nunique(dropna=True) <= 50
    ]
    onehot_cols = st.multiselect("One-Hot Encoding (max 50 unique):", oh_candidates)
    drop_first = st.checkbox("Drop first dummy column (for linear models)", value=False)

    std_cols = st.multiselect("StandardScaler (mean=0, std=1):", num_cols)
    mm_cols = st.multiselect("MinMaxScaler ([0, 1]):", [c for c in num_cols if c not in std_cols])

    selected_with_na = [
        c for c in (label_cols + ord_cols + onehot_cols + std_cols + mm_cols)
        if df[c].isna().any()
    ]
    if selected_with_na:
        st.warning(f"Selected columns still contain NaN values: {selected_with_na}")

    if st.button("Apply Preprocessing"):
        run_transform(
            core.preprocess_data,
            df,
            label_cols=label_cols,
            ordinal_cfg=ordinal_cfg,
            onehot_cols=onehot_cols,
            std_cols=std_cols,
            mm_cols=mm_cols,
            drop_first=drop_first,
            keep_original=keep_orig,
        )

    st.subheader("Current Dataset Preview")
    st.caption(f"Shape: {df.shape[0]:,} rows x {df.shape[1]:,} columns")
    st.dataframe(df.head(30), use_container_width=True)

# 7. EXPORT
else:
    cache_key = (file_key, st.session_state.get("df_version", 0))
    st.write(f"Ready to export **{len(df):,} rows x {df.shape[1]:,} columns**.")

    st.download_button(
        "Download Cleaned Dataset (CSV)",
        data=core.to_csv_bytes(df),
        file_name=f"{file_stem}_cleaned.csv",
        mime="text/csv",
    )

    if st.button("Prepare Excel Workbook (.xlsx)"):
        try:
            st.session_state.excel_cache = (cache_key, core.to_excel_bytes(df))
        except Exception:
            st.error("Could not generate Excel workbook.")
    if st.session_state.get("excel_cache") and st.session_state.excel_cache[0] == cache_key:
        st.download_button(
            "Download Excel Workbook (.xlsx)",
            data=st.session_state.excel_cache[1],
            file_name=f"{file_stem}_analysis.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    if st.button("Prepare Analysis Report (PDF)"):
        try:
            st.session_state.pdf_cache = (cache_key, core.to_pdf_report_bytes(df))
        except Exception:
            st.error("Could not generate PDF report.")
    if st.session_state.get("pdf_cache") and st.session_state.pdf_cache[0] == cache_key:
        st.download_button(
            "Download Analysis Report (PDF)",
            data=st.session_state.pdf_cache[1],
            file_name=f"{file_stem}_report.pdf",
            mime="application/pdf",
        )