import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from datetime import datetime, date
from calendar import monthrange

# ===================== 1. 頁面設定 =====================
st.set_page_config(page_title="全方位績效分析", layout="wide")
st.title("📊 全方位業務績效診斷系統")

try:
    import openpyxl
except ImportError:
    st.error("❌ 缺少套件：openpyxl，請執行 pip install openpyxl")
    st.stop()

# ===================== 2. 工具函式 =====================
def parse_date_robust(v):
    if pd.isna(v): return pd.NaT
    if isinstance(v, (pd.Timestamp, datetime)): return v.date()
    if isinstance(v, date): return v
    s = str(v).strip()
    digits = "".join(ch for ch in s if ch.isdigit())
    if len(digits) >= 8:
        try: return datetime.strptime(digits[:8], "%Y%m%d").date()
        except: pass
    if len(digits) >= 6:
        try: return datetime.strptime(digits[:6] + "01", "%Y%m%d").date()
        except: pass
    try: return pd.to_datetime(v).date()
    except: return pd.NaT

def int_to_yw(v):
    if pd.isna(v): return (np.nan, np.nan)
    v = int(v)
    return v // 100, v % 100

def weeks_diff(y1, w1, y2, w2):
    if pd.isna(y1) or pd.isna(w1) or pd.isna(y2) or pd.isna(w2): return np.nan
    try:
        d1 = date.fromisocalendar(int(y1), int(w1), 1)
        d2 = date.fromisocalendar(int(y2), int(w2), 1)
        return int((d2 - d1).days // 7)
    except: return np.nan

def iso_year_week(d):
    if pd.isna(d): return (np.nan, np.nan)
    iso = d.isocalendar()
    return (int(iso[0]), int(iso[1]))

def yw_to_int(y, w):
    if pd.isna(y) or pd.isna(w): return np.nan
    try: return int(f"{int(y)}{int(w):02d}")
    except: return np.nan

# ===================== 3. 核心運算 =====================

@st.cache_data
def process_data_final(file, threshold_x_error):
    try:
        if file.name.endswith('.csv'):
            df = pd.read_csv(file)
        else:
            df = pd.read_excel(file, engine='openpyxl')
    except Exception as e:
        st.error(f"讀取失敗: {e}")
        st.stop()
        
    colmap = {
        "SALES_NAME": "SALES_NAME",
        "PRODUCT_NAME": "PRODUCT_NAME",
        "AREA_NAME": "AREA_NAME",
        "PP_GROUP_ID": "PP_GROUP_ID",
        "DONE_DATE": "DONE_YEAR_MON" if "DONE_YEAR_MON" in df.columns else "DONE_DATE",
        "BFC_QTY": "BFC_QTY",
        "SHIPMENT_QTY": "SHIPMENT_QTY",
    }
    
    dfn = pd.DataFrame()
    for t, s in colmap.items():
        if s in df.columns: dfn[t] = df[s]
        else: dfn[t] = np.nan
            
    dfn["BFC_QTY"] = pd.to_numeric(dfn["BFC_QTY"], errors="coerce").fillna(0)
    dfn["SHIPMENT_QTY"] = pd.to_numeric(dfn["SHIPMENT_QTY"], errors="coerce")
    dfn["DONE_DATE"] = dfn["DONE_DATE"].apply(parse_date_robust)
    
    done_yw = dfn["DONE_DATE"].apply(iso_year_week)
    dfn["DONE_YW"] = [yw_to_int(y, w) for y, w in done_yw]
    
    df_cleaned = dfn[~dfn["SHIPMENT_QTY"].isna() & ~dfn["DONE_YW"].isna()].copy()
    df_cleaned.sort_values(["DONE_YW", "DONE_DATE"], inplace=True)
    
    GROUP_KEYS = ["SALES_NAME", "PRODUCT_NAME", "AREA_NAME", "PP_GROUP_ID"]
    if df_cleaned["PP_GROUP_ID"].isna().all(): GROUP_KEYS.remove("PP_GROUP_ID")
    
    latest = df_cleaned.drop_duplicates(subset=GROUP_KEYS + ["DONE_YW"], keep="last").copy()
    
    pred = latest["BFC_QTY"].astype(float)
    act = latest["SHIPMENT_QTY"].astype(float)
    latest["ABS_PCT_ERR"] = np.where(act==0, np.nan, (pred-act).abs()/act)
    latest["ACCURACY_SCORE"] = (1 - latest["ABS_PCT_ERR"]).clip(0, 1)

    def calc_metrics(g):
        g = g.sort_values("DONE_YW")
        if g.empty: return pd.Series()

        start_yw = g.iloc[0]["DONE_YW"]
        sy, sw = int_to_yw(start_yw)
        actual_qty = g.iloc[-1]["SHIPMENT_QTY"]
        final_forecast = g.iloc[-1]["BFC_QTY"]
        version_count = len(g)
        
        # 1. 製造指標
        bx = np.nan
        if actual_qty > 0:
            x_mask = g["ABS_PCT_ERR"] <= threshold_x_error
            if x_mask.any():
                f = g.loc[x_mask].iloc[0]
                fy, fw = int_to_yw(f["DONE_YW"])
                bx = weeks_diff(sy, sw, fy, fw)
        
        final_acc_pct = 0.0
        if actual_qty > 0:
            err = abs(final_forecast - actual_qty) / actual_qty
            final_acc_pct = max(0.0, 1.0 - err)

        # 2. 採購指標 (嚴格加權)
        weighted_score = 0.0
        score_breakdown = {"p1":0, "p2":0, "p3":0}
        
        if actual_qty > 0:
            scores = g["ACCURACY_SCORE"].values
            p1 = scores[0:8]
            p2 = scores[8:16]
            p3 = scores[16:]
            
            s1 = np.mean(p1) if len(p1) > 0 else 0.0
            s2 = np.mean(p2) if len(p2) > 0 else 0.0
            s3 = np.mean(p3) if len(p3) > 0 else 0.0
            
            w1, w2, w3 = 0.7, 0.2, 0.1
            weighted_score = (s1 * w1) + (s2 * w2) + (s3 * w3)
            score_breakdown = {"p1":s1, "p2":s2, "p3":s3}

        return pd.Series({
            "實際銷量": actual_qty,
            "最終預測": final_forecast,
            "版本總數": version_count,
            "反應速度X": bx,
            "最終準確率Y": final_acc_pct,
            "加權準確率_採購": weighted_score,
            "P1得分": score_breakdown["p1"],
            "P2得分": score_breakdown["p2"],
            "P3得分": score_breakdown["p3"]
        })

    summary = latest.groupby(GROUP_KEYS, dropna=False).apply(calc_metrics).reset_index()
    return summary, df_cleaned

# ===================== 4. 介面呈現 =====================

uploaded_file = st.file_uploader("📂 請上傳 Excel 檔案", type=['xlsx', 'csv'])

if uploaded_file is not None:
    # 側邊欄設定
    st.sidebar.header("👁️ 分析視角")
    view_mode = st.sidebar.radio("請選擇模式", [
        "1. 製造視角 (反應速度 vs 最終準確率)", 
        "2. 採購視角 (採購分數 vs 最終準確率)",
        "3. 綜合視角 (反應速度 vs 採購分數)"
    ])
    
    st.sidebar.markdown("---")
    st.sidebar.header("⚙️ 參數設定")
    
    # 共用參數
    cutoff_x = st.sidebar.slider("反應速度門檻 (週)", 4, 20, 8)
    cutoff_weighted = st.sidebar.slider("採購加權分數門檻 (%)", 50, 100, 75) / 100.0
    cutoff_y = st.sidebar.slider("最終準確率門檻 (%)", 50, 100, 80) / 100.0
    thr_error = st.sidebar.number_input("誤差認定 (0.2=20%)", 0.05, 0.5, 0.2)

    with st.spinner('🚀 運算中...'):
        df_res, df_raw = process_data_final(uploaded_file, thr_error)
        
    # 篩選
    st.sidebar.markdown("---")
    st.sidebar.subheader("🔍 篩選資料")
    
    all_areas = sorted(df_res["AREA_NAME"].astype(str).unique())
    sel_area = st.sidebar.multiselect("地區", all_areas)
    df_s1 = df_res[df_res["AREA_NAME"].isin(sel_area)] if sel_area else df_res
    
    avail_sales = sorted(df_s1["SALES_NAME"].astype(str).unique())
    sel_sales = st.sidebar.multiselect("業務", avail_sales)
    df_s2 = df_s1[df_s1["SALES_NAME"].isin(sel_sales)] if sel_sales else df_s1
    
    if "PP_GROUP_ID" in df_res.columns:
        avail_groups = sorted(df_s2["PP_GROUP_ID"].astype(str).unique())
        sel_group = st.sidebar.multiselect("產品群組", avail_groups)
        df_s3 = df_s2[df_s2["PP_GROUP_ID"].isin(sel_group)] if sel_group else df_s2
    else: df_s3 = df_s2
        
    avail_prod = sorted(df_s3["PRODUCT_NAME"].astype(str).unique())
    sel_prod = st.sidebar.multiselect("產品", avail_prod)
    df_show = df_s3[df_s3["PRODUCT_NAME"].isin(sel_prod)] if sel_prod else df_s3

    # ================= 視角邏輯與圖表 =================
    
    max_x = max(df_show["反應速度X"].max(), 20)
    if pd.isna(max_x): max_x=20
    df_show["Plot_X"] = df_show["反應速度X"].fillna(max_x + 2)

    chart_key = f"main_chart_{view_mode[:2]}" 
    
    # 關鍵修正：將 'SALES_NAME' 和 'PRODUCT_NAME' 綁定到 custom_data
    # 這樣點擊時就不會抓錯人了
    
    if view_mode.startswith("1"):
        # === 製造視角 ===
        st.subheader("🏭 製造視角：反應速度 vs 最終準確率")
        st.info("目標：↖️ 左上角 (黃金區)。")
        
        def get_quad_mfg(row):
            x, y = row["反應速度X"], row["最終準確率Y"]
            x_pass = (pd.notna(x) and x <= cutoff_x)
            y_pass = (y >= cutoff_y)
            if x_pass and y_pass: return "1.黃金區 (快且準)"
            elif not x_pass and y_pass: return "2.保守區 (慢但準)"
            elif x_pass and not y_pass: return "3.賭徒區 (快但不準)"
            else: return "4.問題區 (慢且不準)"
            
        df_show["象限"] = df_show.apply(get_quad_mfg, axis=1)
        
        fig = px.scatter(
            df_show, x="Plot_X", y="最終準確率Y", color="象限",
            # ★★★ 這裡把兩個關鍵欄位放進 custom_data ★★★
            custom_data=["SALES_NAME", "PRODUCT_NAME"],
            hover_data=["SALES_NAME", "PRODUCT_NAME", "實際銷量"],
            color_discrete_map={"1.黃金區 (快且準)": "green", "2.保守區 (慢但準)": "orange", "3.賭徒區 (快但不準)": "purple", "4.問題區 (慢且不準)": "red"},
            labels={"Plot_X": "反應速度 (週)", "最終準確率Y": "最終準確率 (%)"}
        )
        fig.add_vline(x=cutoff_x, line_dash="dash", line_color="red")
        fig.add_hline(y=cutoff_y, line_dash="dash", line_color="red")
        fig.update_xaxes(range=[-1, max_x+5], title="反應速度 (週) -> 越左越好")
        fig.update_yaxes(range=[0, 1.1], tickformat=".0%", title="最終準確率 (%) -> 越上越好")

    elif view_mode.startswith("2"):
        # === 採購視角 ===
        st.subheader("🛒 採購視角：初期加權分數 vs 最終準確率")
        st.info("目標：↗️ 右上角 (模範生)。")
        
        def get_quad_proc(row):
            w_score = row["加權準確率_採購"]
            f_score = row["最終準確率Y"]
            x_pass = (w_score >= cutoff_weighted)
            y_pass = (f_score >= cutoff_y)
            if x_pass and y_pass: return "A. 模範生 (初期準+最後準)"
            elif not x_pass and y_pass: return "B. 補救型 (初期錯+最後準)"
            elif x_pass and not y_pass: return "C. 虎頭蛇尾 (初期準+最後錯)"
            else: return "D. 狀況外 (全錯)"
            
        df_show["象限"] = df_show.apply(get_quad_proc, axis=1)
        
        fig = px.scatter(
            df_show, x="加權準確率_採購", y="最終準確率Y", color="象限",
            custom_data=["SALES_NAME", "PRODUCT_NAME"], # ★★★ 綁定 ★★★
            hover_data=["SALES_NAME", "PRODUCT_NAME", "實際銷量"],
            color_discrete_map={
                "A. 模範生 (初期準+最後準)": "green", 
                "B. 補救型 (初期錯+最後準)": "orange",
                "C. 虎頭蛇尾 (初期準+最後錯)": "red",
                "D. 狀況外 (全錯)": "gray"
            },
            labels={"加權準確率_採購": "採購加權分數", "最終準確率Y": "出貨準確率"}
        )
        
        fig.add_vline(x=cutoff_weighted, line_dash="dash", line_color="red")
        fig.add_hline(y=cutoff_y, line_dash="dash", line_color="red")
        fig.update_xaxes(range=[0, 1.1], tickformat=".0%", title="採購加權分數 (越右越好)")
        fig.update_yaxes(range=[0, 1.1], tickformat=".0%", title="最終出貨準確率 (越上越好)")

    else:
        # === 3. 綜合視角 ===
        st.subheader("⚖️ 綜合視角：製造速度 vs 採購品質")
        st.info("目標：↖️ 左上角 (完美區) 且 🟢綠燈。")
        
        def get_color_status(row):
            if row["最終準確率Y"] >= cutoff_y: return "🟢 最終出貨準確 (Pass)"
            else: return "🔴 最終出貨失敗 (Fail)"
            
        df_show["最終狀態"] = df_show.apply(get_color_status, axis=1)
        
        fig = px.scatter(
            df_show, x="Plot_X", y="加權準確率_採購", color="最終狀態",
            custom_data=["SALES_NAME", "PRODUCT_NAME"], # ★★★ 綁定 ★★★
            hover_data=["SALES_NAME", "PRODUCT_NAME", "實際銷量", "最終準確率Y"],
            color_discrete_map={
                "🟢 最終出貨準確 (Pass)": "green", 
                "🔴 最終出貨失敗 (Fail)": "red"
            },
            labels={"Plot_X": "反應速度 (週)", "加權準確率_採購": "採購加權分數"}
        )
        
        fig.add_vline(x=cutoff_x, line_dash="dash", line_color="gray")
        fig.add_hline(y=cutoff_weighted, line_dash="dash", line_color="gray")
        fig.update_xaxes(range=[-1, max_x+5], title="反應速度 (週) -> 越左越好")
        fig.update_yaxes(range=[0, 1.1], tickformat=".0%", title="採購加權分數 -> 越上越好")

    selection = st.plotly_chart(fig, use_container_width=True, on_select="rerun", key=chart_key)
    
    # ================= 點擊後的鑽取分析 (共用) =================
    if selection and len(selection["selection"]["points"]) > 0:
        # ★★★ 這裡改成讀取 custom_data，絕對不會錯 ★★★
        point_data = selection["selection"]["points"][0]
        sel_sales = point_data["customdata"][0]  # 第1個綁定資料：業務名
        sel_prod = point_data["customdata"][1]   # 第2個綁定資料：產品名
        
        # 重新去 df_res 裡抓這筆資料 (確保抓到正確的數值)
        # 這裡用 values[0] 是因為篩選出來應該只有一筆，取第一筆
        target_row = df_res[(df_res["SALES_NAME"] == sel_sales) & (df_res["PRODUCT_NAME"] == sel_prod)]
        
        if not target_row.empty:
            selected_row = target_row.iloc[0]
            sel_actual = selected_row["實際銷量"]
            
            st.markdown("---")
            st.subheader(f"🔍 深度診斷：{sel_sales} - {sel_prod}")
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                history_df = df_raw[
                    (df_raw["SALES_NAME"] == sel_sales) & 
                    (df_raw["PRODUCT_NAME"] == sel_prod)
                ].copy()
                
                fig_hist = go.Figure()
                fig_hist.add_trace(go.Scatter(
                    x=history_df["DONE_DATE"], y=history_df["BFC_QTY"],
                    mode='lines+markers', name='預測量', line=dict(color='orange', width=3)
                ))
                fig_hist.add_trace(go.Scatter(
                    x=history_df["DONE_DATE"], y=[sel_actual]*len(history_df),
                    mode='lines', name='實際出貨量', line=dict(color='green', dash='dash')
                ))
                fig_hist.update_layout(title="預測版本演變史", xaxis_title="預測日期", yaxis_title="數量")
                st.plotly_chart(fig_hist, use_container_width=True, key=f"hist_{chart_key}")
                
            with col2:
                st.markdown("### 📊 綜合指標成績")
                st.metric("反應速度", f"{selected_row['反應速度X']:.0f} 週" if pd.notna(selected_row['反應速度X']) else "未達標")
                st.metric("採購總分", f"{selected_row['加權準確率_採購']:.1%}")
                
                final_acc = selected_row["最終準確率Y"]
                if final_acc >= cutoff_y:
                    st.success(f"最終準確率: {final_acc:.1%} (Pass)")
                else:
                    st.error(f"最終準確率: {final_acc:.1%} (Fail)")

                if view_mode.startswith("2") or view_mode.startswith("3"):
                    st.divider()
                    st.write(f"前 8 週: {selected_row['P1得分']:.1%}")
                    st.progress(selected_row['P1得分'])
                    st.write(f"9~16週: {selected_row['P2得分']:.1%}")
                    st.progress(selected_row['P2得分'])
        else:
            st.error("找不到該筆資料，請確認篩選條件。")

    st.markdown("---")
    st.subheader("📋 資料明細")
    df_table = df_show.drop(columns=["Plot_X", "象限", "P1得分", "P2得分", "P3得分", "最終狀態"], errors="ignore").copy()
    for c in ["最終準確率Y", "加權準確率_採購"]:
        df_table[c] = df_table[c].apply(lambda x: f"{x:.1%}")
    st.dataframe(df_table, use_container_width=True)

else:
    st.info("請上傳 Excel 檔案")