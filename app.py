"""Aplicação Dash - Módulo 23 (EBAC Analista de Dados)
Visualiza os gráficos do módulo 22 a partir de ecommerce_estatistica.csv.
Executar:  pip install -r requirements.txt  &&  python app.py
Abrir:     http://127.0.0.1:8050
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, dcc, html, Input, Output

# ---------------------------------------------------------------- dados
df = pd.read_csv("ecommerce_estatistica.csv")

mapa_publico = {"Sem gênero infantil": "Infantil", "Meninos": "Infantil", "Meninas": "Infantil",
                "Bebês": "Infantil", "Unissex": "Sem gênero"}
df["Publico"] = df["Gênero"].replace(mapa_publico)
df.loc[~df["Publico"].isin(["Masculino", "Feminino", "Sem gênero", "Infantil"]), "Publico"] = "Outros"
PUBLICOS = ["Masculino", "Feminino", "Sem gênero", "Infantil", "Outros"]


# ---------------------------------------------------------------- gráficos
def fig_histograma(d):
    fig = px.histogram(d, x="Preço", nbins=20, title="Distribuição dos preços dos produtos")
    fig.add_vline(x=d["Preço"].mean(), line_dash="dash", line_color="red",
                  annotation_text=f"Média R$ {d['Preço'].mean():.2f}")
    fig.update_layout(xaxis_title="Preço (R$)", yaxis_title="Quantidade de produtos")
    return fig


def fig_dispersao(d):
    fig = px.scatter(d, x="Desconto", y="N_Avaliações", color="Nota", log_y=True,
                     hover_name="Título", title="Desconto x número de avaliações (cor = nota)")
    fig.update_layout(xaxis_title="Desconto (%)", yaxis_title="Número de avaliações (escala log)")
    return fig


def fig_mapa_calor(d):
    cols = ["Nota", "N_Avaliações", "Desconto", "Preço", "Qtd_Vendidos_Cod", "Marca_Freq", "Material_Freq"]
    corr = d[cols].corr().round(2)
    fig = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                    title="Mapa de calor da correlação entre as variáveis")
    return fig


def fig_barras(d):
    top = d.groupby("Marca")["Qtd_Vendidos_Cod"].sum().sort_values(ascending=False).head(10).reset_index()
    fig = px.bar(top, x="Marca", y="Qtd_Vendidos_Cod", text_auto=".2s",
                 title="Top 10 marcas por quantidade vendida (estimada)")
    fig.update_layout(xaxis_title="Marca", yaxis_title="Quantidade vendida (estimada)")
    return fig


def fig_pizza(d):
    cont = d["Publico"].value_counts().reset_index()
    cont.columns = ["Publico", "Produtos"]
    return px.pie(cont, names="Publico", values="Produtos", hole=0,
                  title="Participação dos produtos por público")


def fig_densidade(d):
    fig = go.Figure()
    for g in ["Masculino", "Feminino", "Sem gênero"]:
        notas = d.loc[d["Publico"] == g, "Nota"]
        if len(notas) > 1:
            fig.add_trace(go.Histogram(x=notas, histnorm="probability density", name=g,
                                       opacity=0.5, nbinsx=15))
    fig.update_layout(barmode="overlay", title="Densidade das notas por público",
                      xaxis_title="Nota (1 a 5)", yaxis_title="Densidade")
    return fig


def fig_regressao(d):
    fig = px.scatter(d, x="Preço", y="Nota", opacity=0.6, hover_name="Título",
                     title="Regressão linear: preço x nota do produto")
    if len(d) > 1:
        a, b = np.polyfit(d["Preço"], d["Nota"], 1)
        xs = np.linspace(d["Preço"].min(), d["Preço"].max(), 50)
        fig.add_trace(go.Scatter(x=xs, y=a * xs + b, mode="lines", name="Reta de regressão",
                                 line=dict(color="red")))
    fig.update_layout(xaxis_title="Preço (R$)", yaxis_title="Nota")
    return fig


# ---------------------------------------------------------------- layout
app = Dash(__name__)
app.title = "Dashboard E-commerce"

app.layout = html.Div(style={"fontFamily": "Arial", "margin": "20px"}, children=[
    html.H1("Análise de produtos de e-commerce"),
    html.P("Gráficos do módulo 22 em uma aplicação interativa. Use os filtros para atualizar todos os gráficos."),
    html.Div(style={"display": "flex", "gap": "40px"}, children=[
        html.Div([html.Label("Público"),
                  dcc.Checklist(id="filtro-publico", options=PUBLICOS, value=PUBLICOS, inline=True)]),
        html.Div(style={"width": "400px"}, children=[
            html.Label("Faixa de preço (R$)"),
            dcc.RangeSlider(id="filtro-preco", min=0, max=350, step=10, value=[0, 350],
                            marks={i: str(i) for i in range(0, 351, 50)})]),
    ]),
    html.Div(id="resumo", style={"margin": "15px 0", "fontWeight": "bold"}),
    dcc.Graph(id="g-hist"), dcc.Graph(id="g-disp"), dcc.Graph(id="g-calor"),
    dcc.Graph(id="g-barras"), dcc.Graph(id="g-pizza"), dcc.Graph(id="g-dens"), dcc.Graph(id="g-reg"),
])


@app.callback(
    [Output("resumo", "children"), Output("g-hist", "figure"), Output("g-disp", "figure"),
     Output("g-calor", "figure"), Output("g-barras", "figure"), Output("g-pizza", "figure"),
     Output("g-dens", "figure"), Output("g-reg", "figure")],
    [Input("filtro-publico", "value"), Input("filtro-preco", "value")],
)
def atualizar(publicos, faixa):
    d = df[df["Publico"].isin(publicos or []) & df["Preço"].between(faixa[0], faixa[1])]
    if d.empty:
        d = df.iloc[0:0]
    resumo = (f"{len(d)} produtos | preço médio R$ {d['Preço'].mean():.2f} | nota média {d['Nota'].mean():.2f}"
              if len(d) else "Nenhum produto para os filtros escolhidos")
    return (resumo, fig_histograma(d), fig_dispersao(d), fig_mapa_calor(d), fig_barras(d),
            fig_pizza(d), fig_densidade(d), fig_regressao(d))


if __name__ == "__main__":
    app.run(debug=True)
