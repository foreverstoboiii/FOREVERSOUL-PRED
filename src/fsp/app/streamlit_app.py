from __future__ import annotations

import datetime as dt
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from fsp.config import PROJECT_ROOT
from fsp.model.predict import predict_draft

def main() -> None:
    st.set_page_config(
        page_title="Reach Studio",
        page_icon="✦",
        layout="centered",
        initial_sidebar_state="collapsed",
    )

    _render_styles()
    _render_body()


def _render_styles() -> None:
    # ---------------------------------------------------------------------------
    # Editorial Quiet-Luxury CSS (mobile-first, zero boxy template cards)
    # ---------------------------------------------------------------------------
    st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {
        --ink: #1a1917;
        --muted: #6e6a63;
        --line: rgba(26, 25, 23, 0.12);
        --pos: #2d6a4f;
        --neg: #b5473c;
        --amber: #8f5e16;
    }

    @media (prefers-color-scheme: dark) {
        :root {
            --ink: #f1efe9;
            --muted: #9e9990;
            --line: rgba(241, 239, 233, 0.14);
            --pos: #6ab08c;
            --neg: #de7d72;
            --amber: #e2b46b;
        }
    }

    #MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }

    .block-container {
        max-width: 740px !important;
        padding: 1.6rem 1.2rem 4rem 1.2rem !important;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .rs-masthead {
        padding-bottom: 1rem;
        margin-bottom: 1.25rem;
        border-bottom: 1px solid var(--line);
    }
    .rs-kicker {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.70rem;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        color: var(--muted);
        margin-bottom: 0.25rem;
    }
    .rs-title {
        font-family: 'Instrument Serif', Georgia, serif;
        font-size: clamp(2.1rem, 6vw, 3.0rem);
        font-weight: 400;
        line-height: 1.05;
        margin: 0;
        letter-spacing: -0.01em;
    }
    .rs-sub {
        font-size: 0.92rem;
        color: var(--muted);
        margin-top: 0.45rem;
        line-height: 1.45;
    }

    .rs-verdict-wrap {
        padding: 1.4rem 0 1.2rem 0;
        border-top: 1px solid var(--line);
        border-bottom: 1px solid var(--line);
        margin: 1.2rem 0 1.5rem 0;
    }
    .rs-verdict-kicker {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: var(--muted);
    }
    .rs-hero-row {
        display: flex;
        flex-wrap: wrap;
        align-items: baseline;
        gap: 1rem;
        margin: 0.3rem 0 0.75rem 0;
    }
    .rs-hero-num {
        font-family: 'Instrument Serif', Georgia, serif;
        font-size: clamp(3.0rem, 9vw, 4.2rem);
        line-height: 0.95;
        letter-spacing: -0.02em;
    }
    .rs-hero-label {
        font-size: 1.1rem;
        font-weight: 500;
    }
    .rs-pos { color: var(--pos); }
    .rs-neg { color: var(--neg); }
    .rs-neu { color: var(--muted); }
    .rs-ood-badge {
        display: inline-block;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        padding: 0.22rem 0.55rem;
        border-radius: 999px;
        border: 1px solid var(--line);
        color: var(--muted);
    }
    .rs-ood-high {
        border-color: var(--neg);
        color: var(--neg);
    }
    .rs-ood-med {
        border-color: var(--amber);
        color: var(--amber);
    }
    .rs-inline-stats {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.75rem;
        padding-top: 0.85rem;
        border-top: 1px solid var(--line);
    }
    .rs-stat-k {
        font-size: 0.74rem;
        color: var(--muted);
        margin-bottom: 0.12rem;
    }
    .rs-stat-v {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.0rem;
        font-weight: 500;
    }

    .rs-sec {
        margin-top: 1.8rem;
        padding-top: 1.2rem;
        border-top: 1px solid var(--line);
    }
    .rs-sec-num {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        letter-spacing: 0.14em;
        color: var(--muted);
        text-transform: uppercase;
    }
    .rs-sec-title {
        font-family: 'Instrument Serif', Georgia, serif;
        font-size: 1.65rem;
        font-weight: 400;
        margin: 0.12rem 0 0.35rem 0;
        line-height: 1.15;
    }
    .rs-note {
        font-size: 0.88rem;
        color: var(--muted);
        line-height: 1.5;
        margin-bottom: 0.85rem;
    }
    .rs-tip {
        padding: 0.55rem 0;
        border-bottom: 1px solid var(--line);
        font-size: 0.92rem;
        line-height: 1.45;
    }
    .rs-tip:last-child { border-bottom: none; }

    button[data-baseweb="tab"] {
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.76rem !important;
        letter-spacing: 0.08em !important;
        text-transform: uppercase !important;
    }
    div[data-testid="stFormSubmitButton"] button {
        border-radius: 4px !important;
        font-weight: 500 !important;
        letter-spacing: 0.02em !important;
        padding: 0.6rem 1rem !important;
    }
    @media (max-width: 600px) {
        .block-container { padding: 1rem 0.85rem 3rem 0.85rem !important; }
        .rs-inline-stats { gap: 0.5rem; }
        .rs-stat-v { font-size: 0.9rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _transparent(chart: alt.Chart) -> alt.Chart:
    return (
        chart.configure_view(stroke=None, fill="transparent")
        .configure(background="transparent")
        .configure_axis(
            gridColor="rgba(128,128,128,0.16)",
            domainColor="rgba(128,128,128,0.28)",
            tickColor="transparent",
            labelFont="Inter, sans-serif",
            titleFont="Inter, sans-serif",
            labelFontSize=11,
            titleFontSize=11,
            labelColor="#88847c",
            titleColor="#88847c",
        )
        .configure_legend(labelColor="#88847c", titleColor="#88847c", labelFontSize=11)
    )


@st.cache_resource(show_spinner=False)
def _load_bundle_analytics(path: str) -> dict | None:
    if not Path(path).exists():
        return None
    b = joblib.load(path)
    return b.get("analytics")


def _render_body() -> None:
    # ---------------------------------------------------------------------------
    # Masthead
    # ---------------------------------------------------------------------------
    st.markdown(
        """
        <div class="rs-masthead">
          <div class="rs-kicker">Editorial ML · v2</div>
          <h1 class="rs-title">Reach Studio</h1>
          <div class="rs-sub">Холодный фильтр перед публикацией: прогноз относительно текущей нормы канала, детектор новизны и прозрачная анатомия модели.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    bundle_path = PROJECT_ROOT / "models" / "model_bundle.joblib"
    if not Path(bundle_path).exists():
        st.error(
            f"Модель не найдена: `{bundle_path}`. "
            "Загрузите `model_bundle.joblib` в папку `models/` или выполните `python -m fsp train` локально."
        )
        st.stop()

    tab_draft, tab_anatomy = st.tabs(["Черновик", "Анатомия модели"])

    # ---------------------------------------------------------------------------
    # TAB 1 — Mobile-First Draft Scoring
    # ---------------------------------------------------------------------------
    with tab_draft:
        with st.form("draft_form", border=False):
            text = st.text_area(
                "Текст поста / слайдов",
                height=190,
                placeholder="[HOOK]\nТы не устал от людей.\nТы устал притворяться.\n\n[1]\n...\n\n[FINAL]\n...",
            )

            c1, c2, c3 = st.columns([1.1, 1.0, 0.9])
            with c1:
                media_type = st.selectbox(
                    "Формат",
                    ["carousel", "reel", "image"],
                    format_func=lambda x: {"carousel": "Карусель", "reel": "Reels", "image": "Фото"}[x],
                )
            with c2:
                pub_date = st.date_input("Дата", value=dt.date.today() + dt.timedelta(days=1))
            with c3:
                pub_time = st.time_input("Время", value=dt.time(21, 0))

            with st.expander("Подпись и длительность (необязательно)"):
                caption = st.text_area("Подпись (caption)", height=70, placeholder="Короткая подводка и #хэштеги")
                duration_s = float(
                    st.number_input("Длительность Reels (сек.)", min_value=0.0, max_value=300.0, value=0.0, step=1.0)
                )

            submitted = st.form_submit_button("Оценить черновик", use_container_width=True)

        if submitted:
            if not text.strip():
                st.warning("Добавь текст черновика.")
            else:
                publish_dt = dt.datetime.combine(pub_date, pub_time)
                with st.spinner("Считаю прогноз и SHAP..."):
                    res = predict_draft(
                        text=text,
                        media_type=media_type,
                        publish_dt=publish_dt,
                        caption=caption,
                        duration_s=duration_s,
                        bundle_path=bundle_path,
                        top_k=5,
                    )

                pct = res["pct_vs_median"]
                lvl = res["verdict_level"]
                tone_cls = "rs-pos" if lvl == "strong" else ("rs-neg" if lvl == "weak" else "rs-neu")
                novelty = res["novelty"]
                ood_cls = "rs-ood-high" if novelty["level"] == "high" else ("rs-ood-med" if novelty["level"] == "medium" else "")
                reach_str = f"~{res['est_reach']:,}".replace(",", " ")

                st.markdown(
                    f"""
                    <div class="rs-verdict-wrap">
                      <div class="rs-verdict-kicker">Прогноз к текущей норме формата</div>
                      <div class="rs-hero-row">
                        <div class="rs-hero-num {tone_cls}">×{res['multiplier']:.2f}</div>
                        <div>
                          <div class="rs-hero-label {tone_cls}">{res['verdict']} ({pct:+.0f}%)</div>
                          <span class="rs-ood-badge {ood_cls}">{novelty['label_ru']} · d={novelty['distance']:.2f}</span>
                        </div>
                      </div>
                      <div class="rs-inline-stats">
                        <div>
                          <div class="rs-stat-k">Шанс в топ-33%</div>
                          <div class="rs-stat-v">{res['hit_prob_top33']:.0f}%</div>
                        </div>
                        <div>
                          <div class="rs-stat-k">Ожидаемый охват</div>
                          <div class="rs-stat-v">{reach_str}</div>
                        </div>
                        <div>
                          <div class="rs-stat-k">Коридор 70%</div>
                          <div class="rs-stat-v">×{res['mult_low']:.2f}–{res['mult_high']:.2f}</div>
                        </div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if novelty["level"] == "high" and novelty.get("warning"):
                    st.error(novelty["warning"])
                elif novelty["level"] == "medium" and novelty.get("warning"):
                    st.warning(novelty["warning"])

                combined = res["top_positive"] + res["top_negative"]
                if combined:
                    st.markdown(
                        '<div class="rs-sec-num">Локальный SHAP</div>'
                        '<h3 class="rs-sec-title">Что двигает прогноз</h3>'
                        '<div class="rs-note">Каждая полоса показывает, на сколько процентов группа признаков сдвинула прогноз вверх или вниз относительно базового уровня канала.</div>',
                        unsafe_allow_html=True,
                    )
                    cdf = pd.DataFrame(combined)
                    cdf["direction"] = cdf["pct_impact"].map(lambda v: "Вверх" if v >= 0 else "Вниз")
                    cdf["pct_label"] = cdf["pct_impact"].map(lambda v: f"{v:+.0f}%")

                    bars = (
                        alt.Chart(cdf)
                        .mark_bar(cornerRadius=2, height=18)
                        .encode(
                            x=alt.X("pct_impact:Q", title="Влияние на охват (%)"),
                            y=alt.Y("label:N", sort="-x", title=None),
                            color=alt.Color(
                                "direction:N",
                                scale=alt.Scale(domain=["Вверх", "Вниз"], range=["#2d6a4f", "#b5473c"]),
                                legend=None,
                            ),
                            tooltip=[
                                alt.Tooltip("label:N", title="Фактор"),
                                alt.Tooltip("pct_impact:Q", title="Влияние (%)", format="+.1f"),
                            ],
                        )
                    )
                    zero_line = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#88847c", strokeDash=[3, 3]).encode(x="x:Q")
                    st.altair_chart(_transparent((bars + zero_line).properties(height=max(180, 38 * len(cdf)))), use_container_width=True)

                if res["tips"]:
                    st.markdown(
                        '<div class="rs-sec"><div class="rs-sec-num">Рекомендации</div>'
                        '<h3 class="rs-sec-title">Что докрутить</h3></div>',
                        unsafe_allow_html=True,
                    )
                    for tip in res["tips"]:
                        st.markdown(f'<div class="rs-tip">— {tip}</div>', unsafe_allow_html=True)

                st.markdown(
                    '<div class="rs-sec"><div class="rs-sec-num">Мост ML → LLM</div>'
                    '<h3 class="rs-sec-title">Бриф для LLM-редактора</h3>'
                    '<div class="rs-note">Скопируй и вставь в любой чат с LLM, чтобы пересобрать слабые места.</div></div>',
                    unsafe_allow_html=True,
                )
                st.code(res["llm_brief"], language="markdown")

                with st.expander("Технические детали"):
                    fmt_med = int(round(res["format_median_reach"]))
                    st.write(f"- Модель: `{res['exp_id']}` (`{res['model_name']}`)")
                    st.write(f"- Медиана формата: `{fmt_med:,}`".replace(",", " "))
                    st.write(f"- Лог-прогноз `y_hat`: `{res['y_hat']:+.4f}`")


    # ---------------------------------------------------------------------------
    # TAB 2 — Anatomy of the Model (Anonymized Data Viz)
    # ---------------------------------------------------------------------------
    with tab_anatomy:
        analytics = _load_bundle_analytics(str(bundle_path))
        if not analytics:
            st.info("Агрегированная аналитика появится после переобучения (`python -m fsp train`).")
        else:
            st.markdown(
                f'<div class="rs-note">Построено по обезличенным агрегатам обучения '
                f'(<code>{analytics["n_mature"]}</code> зрелых постов: '
                f'<code>{analytics["n_train_val"]}</code> train/CV и '
                f'<code>{analytics["n_test"]}</code> будущий holdout-тест). Сырые тексты и ID сюда не попадают.</div>',
                unsafe_allow_html=True,
            )

            # 1. Target Distribution
            st.markdown(
                '<div class="rs-sec-num">01 · Таргет</div>'
                '<h3 class="rs-sec-title">Зачем логарифм вместо сырых охватов</h3>'
                '<div class="rs-note">Обычный охват имеет огромный хвост от редких залетов — один вирусный пост сломает MSE/RMSE. '
                'Поэтому мы предсказываем <code>y = log(охват / медиана прошлых постов формата)</code> строго через <code>shift(1)</code>. '
                'Ноль означает обычный пост (×1.0), пунктир справа — порог попадания в топ-33%.</div>',
                unsafe_allow_html=True,
            )
            tdf = pd.DataFrame(analytics["target_dist"])
            hist_y = (
                alt.Chart(tdf)
                .mark_bar(opacity=0.82, cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
                .encode(
                    x=alt.X("y:Q", bin=alt.Bin(maxbins=26), title="Относительный лог-охват (y)"),
                    y=alt.Y("count():Q", title="Число постов"),
                    color=alt.Color(
                        "media_type:N",
                        title="Формат",
                        scale=alt.Scale(domain=["carousel", "reel", "image"], range=["#2d6a4f", "#5c6b73", "#b59d7e"]),
                    ),
                )
            )
            rule_zero = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color="#88847c", strokeWidth=1.5).encode(x="x:Q")
            rule_top = (
                alt.Chart(pd.DataFrame({"x": [analytics["top33_threshold"]]}))
                .mark_rule(color="#2d6a4f", strokeDash=[4, 3], strokeWidth=1.5)
                .encode(x="x:Q")
            )
            st.altair_chart(_transparent((hist_y + rule_zero + rule_top).properties(height=250)), use_container_width=True)

            # 2. Time Slots
            if analytics.get("time_slots"):
                st.markdown(
                    '<div class="rs-sec"><div class="rs-sec-num">02 · Время суток</div>'
                    '<h3 class="rs-sec-title">Почему слоты, а не точные часы</h3>'
                    '<div class="rs-note">На 450 постах деревья переобучаются на шум отдельных часов (18:00 vs 19:00). '
                    'Грубые слоты показывают реальный устойчивый тренд: вечерние и поздние публикации стабильнее выше нормы ×1.0.</div></div>',
                    unsafe_allow_html=True,
                )
                sdf = pd.DataFrame(analytics["time_slots"])
                bar_t = (
                    alt.Chart(sdf)
                    .mark_bar(cornerRadius=2, height=22, color="#2d6a4f", opacity=0.85)
                    .encode(
                        x=alt.X("median_mult:Q", title="Медианный множитель к норме (×)"),
                        y=alt.Y("label:N", sort=alt.SortField("slot", order="ascending"), title=None),
                        tooltip=[
                            alt.Tooltip("label:N", title="Слот"),
                            alt.Tooltip("n:Q", title="Постов"),
                            alt.Tooltip("median_mult:Q", title="Медиана ×", format=".2f"),
                        ],
                    )
                )
                rule_one = alt.Chart(pd.DataFrame({"x": [1.0]})).mark_rule(color="#88847c", strokeDash=[3, 3]).encode(x="x:Q")
                st.altair_chart(_transparent((bar_t + rule_one).properties(height=210)), use_container_width=True)

            # 3. Global SHAP
            if analytics.get("global_shap"):
                st.markdown(
                    '<div class="rs-sec"><div class="rs-sec-num">03 · Глобальный SHAP</div>'
                    '<h3 class="rs-sec-title">На что модель опирается чаще всего</h3>'
                    '<div class="rs-note">Средний модуль вклада признака на отложенном будущем тесте. '
                    'В отличие от v1, здесь нет одного доминирующего шума — вес распределён между смыслом текста, стилем хука, хэштегами и слотом времени.</div></div>',
                    unsafe_allow_html=True,
                )
                gdf = pd.DataFrame(analytics["global_shap"])
                rules = (
                    alt.Chart(gdf)
                    .mark_rule(color="#88847c", opacity=0.45, strokeWidth=1.5)
                    .encode(x="mean_abs_shap:Q", y=alt.Y("label:N", sort="-x", title=None))
                )
                dots = (
                    alt.Chart(gdf)
                    .mark_circle(size=90, color="#2d6a4f")
                    .encode(
                        x=alt.X("mean_abs_shap:Q", title="Средний |SHAP| на тесте"),
                        y=alt.Y("label:N", sort="-x", title=None),
                        tooltip=[
                            alt.Tooltip("label:N", title="Признак"),
                            alt.Tooltip("mean_abs_shap:Q", title="Средний |SHAP|", format=".4f"),
                        ],
                    )
                )
                st.altair_chart(_transparent((rules + dots).properties(height=280)), use_container_width=True)

            # 4. Experiment Progression
            st.markdown(
                '<div class="rs-sec"><div class="rs-sec-num">04 · Валидация</div>'
                '<h3 class="rs-sec-title">Как росло качество (Spearman ρ)</h3>'
                '<div class="rs-note">MAE в одиночку обманывает: тупой прогноз «0 = как всегда» имеет низкий MAE, но нулевую пользу. '
                'Поэтому мы сравниваем шаги по ранговой корреляции <code>Spearman</code> на <code>TimeSeriesSplit(gap=5)</code> и на будущем тесте.</div></div>',
                unsafe_allow_html=True,
            )
            edf = pd.DataFrame(analytics["experiments"])
            edf_long = edf.melt(
                id_vars=["exp_id"],
                value_vars=["tg_cv_spearman", "test_spearman"],
                var_name="split",
                value_name="spearman",
            )
            edf_long["split"] = edf_long["split"].map({"tg_cv_spearman": "TG-era CV", "test_spearman": "Holdout Test"})
            exp_chart = (
                alt.Chart(edf_long)
                .mark_bar(cornerRadius=2)
                .encode(
                    x=alt.X("spearman:Q", title="Spearman ρ (выше = лучше)"),
                    y=alt.Y("exp_id:N", sort=edf["exp_id"].tolist(), title=None),
                    yOffset="split:N",
                    color=alt.Color(
                        "split:N",
                        title="Срез",
                        scale=alt.Scale(domain=["TG-era CV", "Holdout Test"], range=["#7d8c85", "#2d6a4f"]),
                    ),
                    tooltip=[
                        alt.Tooltip("exp_id:N", title="Эксперимент"),
                        alt.Tooltip("split:N", title="Срез"),
                        alt.Tooltip("spearman:Q", title="Spearman", format="+.3f"),
                    ],
                )
            )
            zero_sp = alt.Chart(pd.DataFrame({"x": [0.0]})).mark_rule(color="#88847c", strokeDash=[3, 3]).encode(x="x:Q")
            st.altair_chart(_transparent((exp_chart + zero_sp).properties(height=300)), use_container_width=True)

            # 5. Residuals & Uncertainty
            st.markdown(
                f'<div class="rs-sec"><div class="rs-sec-num">05 · Неопределённость</div>'
                f'<h3 class="rs-sec-title">Откуда берётся коридор 70%</h3>'
                f'<div class="rs-note">Гистограмма ошибок модели на кросс-валидации (<code>y_true − y_pred</code>). '
                f'Заштрихованный отрезок <code>[{analytics["res_q15"]:+.2f}, {analytics["res_q85"]:+.2f}]</code> — реальные 70% прошлых ошибок; '
                f'Brier score вероятности топ-33% на тесте: <code>{analytics["brier_test"]:.3f}</code>.</div></div>',
                unsafe_allow_html=True,
            )
            rdf = pd.DataFrame({"resid": analytics["oof_residuals"]})
            res_hist = (
                alt.Chart(rdf)
                .mark_bar(color="#5c6b73", opacity=0.78, cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
                .encode(
                    x=alt.X("resid:Q", bin=alt.Bin(maxbins=24), title="Ошибка на CV (лог-охват)"),
                    y=alt.Y("count():Q", title="Число постов"),
                )
            )
            band = (
                alt.Chart(pd.DataFrame({"x1": [analytics["res_q15"]], "x2": [analytics["res_q85"]]}))
                .mark_rect(opacity=0.14, color="#2d6a4f")
                .encode(x="x1:Q", x2="x2:Q")
            )
            st.altair_chart(_transparent((band + res_hist).properties(height=210)), use_container_width=True)


if __name__ == "__main__":
    main()
