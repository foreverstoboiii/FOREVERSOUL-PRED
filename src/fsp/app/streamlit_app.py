from __future__ import annotations

import datetime as dt
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from fsp.config import PROJECT_ROOT
from fsp.model.predict import predict_draft

st.set_page_config(
    page_title="Оценка черновика поста",
    page_icon="✦",
    layout="centered",
)

st.title("✦ Оценка черновика")
st.caption("Прогноз охвата относительно твоих обычных постов и понятные причины, что тянет вверх и вниз.")

bundle_path = PROJECT_ROOT / "models" / "model_bundle.joblib"
if not Path(bundle_path).exists():
    st.error(f"Модель не найдена: `{bundle_path}`. Сначала запусти `python -m fsp train`.")
    st.stop()

with st.form("draft_form"):
    text = st.text_area(
        "Текст поста / слайдов",
        height=220,
        placeholder="[HOOK]\nТы не устал от людей.\nТы устал притворяться.\n\n[1]\n...\n\n[FINAL]\n...",
    )
    caption = st.text_area("Подпись (caption, необязательно)", height=80, placeholder="Короткая подпись и #хэштеги")

    col1, col2, col3 = st.columns(3)
    with col1:
        media_type = st.selectbox("Формат", ["carousel", "reel", "image"])
    with col2:
        pub_date = st.date_input("Дата публикации", value=dt.date.today() + dt.timedelta(days=1))
    with col3:
        pub_time = st.time_input("Время (UTC+5)", value=dt.time(19, 0))

    duration_s = 0.0
    if media_type == "reel":
        duration_s = float(
            st.number_input("Длительность Reels (сек.)", min_value=0.0, max_value=300.0, value=12.0, step=1.0)
        )

    submitted = st.form_submit_button("Оценить пост", use_container_width=True)

if submitted:
    if not text.strip():
        st.warning("Введите текст черновика.")
    else:
        publish_dt = dt.datetime.combine(pub_date, pub_time)
        res = predict_draft(
            text=text,
            media_type=media_type,
            publish_dt=publish_dt,
            caption=caption,
            duration_s=duration_s,
            bundle_path=bundle_path,
            top_k=5,
        )

        st.divider()

        pct = res["pct_vs_median"]
        pct_str = f"{pct:+.0f}%"
        banner_text = f"**{res['verdict']}** — прогноз **{pct_str}** к обычному охвату формата."
        if res["verdict_level"] == "strong":
            st.success(banner_text)
        elif res["verdict_level"] == "weak":
            st.warning(banner_text)
        else:
            st.info(banner_text)

        m1, m2, m3 = st.columns(3)
        m1.metric("Прогноз к норме", f"×{res['multiplier']:.2f}")
        m2.metric("Ожидаемый охват", f"{res['est_reach']:,}".replace(",", " "))
        m3.metric("Реалистичный коридор (70%)", f"×{res['mult_low']:.2f} – ×{res['mult_high']:.2f}")

        st.write("")
        c_pos, c_neg = st.columns(2)
        with c_pos:
            st.subheader("Что тянет вверх")
            if res["top_positive"]:
                for f in res["top_positive"]:
                    st.write(f"**+{f['pct_impact']:.0f}%** — {f['label']} (`{f['value']}`)")
            else:
                st.write("Выраженных плюсов нет.")
        with c_neg:
            st.subheader("Что тянет вниз")
            if res["top_negative"]:
                for f in res["top_negative"]:
                    st.write(f"**{f['pct_impact']:.0f}%** — {f['label']} (`{f['value']}`)")
            else:
                st.write("Выраженных минусов нет.")

        combined = res["top_positive"] + res["top_negative"]
        if combined:
            st.write("")
            st.subheader("Вклад факторов в % к охвату")
            chart_df = pd.DataFrame(combined)
            chart_df["factor"] = chart_df["label"] + " (" + chart_df["value"].astype(str) + ")"
            chart_df["direction"] = chart_df["pct_impact"].map(lambda v: "Вверх" if v >= 0 else "Вниз")

            chart = (
                alt.Chart(chart_df)
                .mark_bar(cornerRadius=3)
                .encode(
                    x=alt.X("pct_impact:Q", title="Влияние на охват (%)"),
                    y=alt.Y("factor:N", sort="-x", title=None),
                    color=alt.Color(
                        "direction:N",
                        scale=alt.Scale(domain=["Вверх", "Вниз"], range=["#2e7d32", "#c62828"]),
                        legend=None,
                    ),
                    tooltip=[
                        alt.Tooltip("label:N", title="Фактор"),
                        alt.Tooltip("value:N", title="Значение"),
                        alt.Tooltip("pct_impact:Q", title="Влияние (%)", format="+.1f"),
                    ],
                )
                .properties(height=max(220, 32 * len(chart_df)))
            )
            st.altair_chart(chart, use_container_width=True)

        if res["tips"]:
            st.subheader("Что попробовать улучшить")
            for tip in res["tips"]:
                st.write(f"- {tip}")

        with st.expander("Технические детали"):
            fmt_med = int(round(res["format_median_reach"]))
            st.write(f"- **Модель:** `{res['model_name']}`")
            st.write(f"- **Текущая медиана формата:** `{fmt_med:,}`".replace(",", " "))
            st.write(f"- **Сырой лог-прогноз (`y_hat`):** `{res['y_hat']:+.4f}`")
