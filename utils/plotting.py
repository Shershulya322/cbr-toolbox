import pandas as pd
import plotly.express as px

COLORS = ["#6363d8", "#42a68e", "#e5aa56", "#9b7cdb", "#d97e91", "#62a9cb"]


def style(fig, title):
    fig.update_layout(title=dict(text=title, font=dict(size=14)), colorway=COLORS,
                      height=370, font=dict(size=12),
                      margin=dict(l=25, r=20, t=55, b=65), legend_title_text="",
                      legend=dict(orientation="h", yanchor="top", y=-.2, x=0, font=dict(size=11)),
                      hoverlabel=dict(font_size=12))
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(zeroline=False)
    return fig


def accuracy_plot(rows):
    frame = pd.DataFrame(rows).sort_values("k")
    frame["Конфигурация"] = frame["metric"] + frame["weighted"].map({True: " · с весами", False: " · без весов"})
    return style(px.line(frame, x="k", y="accuracy", color="Конфигурация", markers=True,
                         error_y="std", color_discrete_sequence=COLORS, labels={"accuracy": "Точность, %", "k": "Число соседей k", "std": "Ст. откл."}), "Точность классификации по k")


def votes_plot(votes):
    frame = pd.DataFrame(votes)
    frame["Метка класса"] = frame["class"].map(str)
    return style(px.bar(frame, x="Метка класса", y="count", text="count", color_discrete_sequence=COLORS, labels={"count": "Число голосов"}), "Голоса классов")


def distances_plot(neighbors, target):
    frame = pd.DataFrame(neighbors)
    frame["Класс соседа"] = frame[target].map(str)
    return style(px.bar(frame, x="Место", y="Расстояние", color="Класс соседа", color_discrete_sequence=COLORS, hover_data=["_id"]), "Расстояния ближайших прецедентов")


def distribution_plot(frame, target):
    counts = frame[target].map(str).value_counts().rename_axis("Класс").reset_index(name="Объектов")
    return style(px.bar(counts, x="Класс", y="Объектов", text="Объектов", color_discrete_sequence=COLORS), "Распределение классов")


def confusion_plot(result):
    return style(px.imshow(result["confusion"], x=[str(v) for v in result["labels"]], y=[str(v) for v in result["labels"]],
                           text_auto=True, color_continuous_scale="Blues", labels=dict(x="Прогноз", y="Факт", color="Объектов")), "Матрица ошибок · фиксированный контроль")


def html_bytes(fig):
    # Embed plotly.js for an actually offline, portable report.
    return fig.update_layout(template="plotly_white").to_html(full_html=True, include_plotlyjs=True).encode("utf-8")
