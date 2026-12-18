#!/usr/bin/env python3
"""Tabela de resultados (média por modelo) com teste estatístico entre os top-N de cada métrica.

TABELA LaTeX
  * Mostra a MÉDIA entre folds (métrica@k) de TODOS os modelos listados em `models`.
  * Não mostra desvio padrão nem intervalo de confiança.
  * Para CADA métrica, os `top_n_tested` modelos de maior média (padrão: 3) são
    comparados entre si; o conjunto testado pode mudar de uma métrica para outra.
  * Só recebem símbolo (sobrescrito) os modelos que ganharam ou empataram:
        symbol_win : o melhor da métrica é significativamente superior aos outros testados
        symbol_tie : sem diferença significativa em relação ao melhor
                     (inclui o próprio melhor, quando ele não vence todos)
    Modelos fora do top-N da métrica, ou significativamente inferiores ao melhor,
    ficam sem símbolo (no CSV, o status "loss" continua registrado).

TESTE ESTATÍSTICO
  Wilcoxon signed-rank PAREADO por fold, BILATERAL, com correção para múltiplas
  comparações (Holm por padrão; Bonferroni opcional), nível `alpha` (family-wise).
  Cada métrica é uma família de testes separada (não há correção entre métricas).
  A conclusão vale para "o melhor supera os concorrentes mais próximos"; os modelos
  fora do top-N não são testados.

SAÍDAS ADICIONAIS (CSV)
  <saida>_resumo.csv : média, desvio, IC, n_folds, ranking por média, se foi testado e
                       status (win/tie/loss); desvio e IC só aparecem aqui, não na tabela
  <saida>_testes.csv : cada comparação: p bruto, p ajustado, W+/W-, etc.

Formato de entrada:
    {"<dataset>/<modelo>": {"metrics": {"1": {"mrr@20": ..., ...}, "2": {...}}, "failures": {}}, ...}

Uso:
    python export_stats.py resultados.json -c config.yaml -o tabela.tex

Uso como módulo:
    from export_stats import load_config, run
    latex, resumo_df, testes_df = run(results_dict, load_config("config.yaml"))

Pacotes LaTeX: booktabs, graphicx (fit_mode: exact), adjustbox (fit_mode: shrink),
rotating (orientation: landscape). Os símbolos padrão (\\uparrow, \\approx) não exigem
pacote extra; se trocar por \\blacktriangle etc., carregue amssymb.

Dependências: numpy, pandas, scipy (>= 1.9), pyyaml.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats as sps

DEFAULTS: dict = {
    "input": None,                 # caminho do JSON (pode vir pela CLI)
    "output": "tabela.tex",
    "output_summary_csv": None,    # None -> <output>_resumo.csv
    "output_tests_csv": None,      # None -> <output>_testes.csv
    "dataset": None,               # filtra pelo prefixo "<dataset>/" das chaves
    "models": None,                # modelos EXIBIDOS (e ordem); None = todos, na ordem do JSON
    "top_n_tested": 3,             # por métrica, testa os N modelos de maior média; None = todos os exibidos
    "model_labels": {},
    "model_header": "Modelo",
    "metrics": ["recall", "precision", "f1", "ndcg", "hr", "mrr",
                "accuracy", "coverage", "diversity", "novelty"],
    "metric_labels": {},
    "lower_is_better": [],         # métricas em que MENOR é melhor (nenhuma, por padrão)
    "k": 20,                       # corte analisado
    # --- estatística
    "alpha": 0.05,                 # nível de significância FAMILY-WISE (antes da correção)
    "comparison": "best_vs_all",   # best_vs_all (m = N-1) | all_pairs (m = N(N-1)/2), N = top_n_tested
    "correction": "holm",          # holm | bonferroni
    "confidence_level": None,      # só CSV; None -> 1 - alpha
    "ci_method": "t",              # só CSV; t | nadeau_bengio
    # --- símbolos (LaTeX em modo matemático, sem os $)
    "symbol_win": r"\uparrow",
    "symbol_tie": r"\approx",
    # --- layout
    "orientation": "portrait",
    "font_size": "small",
    "decimals": 3,
    "multiplier": 1,               # 100 para exibir em %
    "bold_best": True,             # negrito na maior média de cada coluna
    "sort_by": None,               # ex.: "ndcg" (ordem decrescente de média em @k)
    "fit_width": True,
    "table_width": "auto",
    "fit_mode": "exact",           # exact: \resizebox | shrink: adjustbox
    "tabcolsep": 4,
    "position": "htbp",
    "caption": None,
    "label": None,
    "standalone": False,
}

DEFAULT_METRIC_LABELS = {
    "recall": "Recall", "precision": "Precision", "f1": "F1",
    "ndcg": "NDCG", "hr": "HR", "mrr": "MRR", "accuracy": "Accuracy",
    "coverage": "Coverage", "diversity": "Diversity", "novelty": "Novelty",
}

FONT_SIZES = {"tiny", "scriptsize", "footnotesize", "small", "normalsize", "large", "Large"}
ORIENTATIONS = {"portrait", "landscape"}
FIT_MODES = {"exact", "shrink"}
CI_METHODS = {"t", "nadeau_bengio"}
COMPARISONS = {"best_vs_all", "all_pairs"}
CORRECTIONS = {"holm": "Holm", "bonferroni": "Bonferroni"}


def _warn(msg: str) -> None:
    print(f"[aviso] {msg}", file=sys.stderr)


def _natural_key(s: str) -> list:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(s))]


# --------------------------------------------------------------------------- config
def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        user = yaml.safe_load(f) or {}
    unknown = set(user) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Chaves desconhecidas no YAML: {sorted(unknown)}")
    return validate_config({**DEFAULTS, **user})


def validate_config(cfg: dict) -> dict:
    for key, allowed in (("orientation", ORIENTATIONS), ("font_size", FONT_SIZES),
                         ("fit_mode", FIT_MODES), ("ci_method", CI_METHODS),
                         ("comparison", COMPARISONS), ("correction", set(CORRECTIONS))):
        if cfg[key] not in allowed:
            raise ValueError(f"{key} deve ser um de {sorted(allowed)}")
    if not cfg["metrics"]:
        raise ValueError("'metrics' não pode ser vazio")
    if not 0.0 < float(cfg["alpha"]) < 1.0:
        raise ValueError("alpha deve estar em (0, 1)")
    cfg["k"] = int(cfg["k"])
    cfg["alpha"] = float(cfg["alpha"])
    if cfg["confidence_level"] is None:
        cfg["confidence_level"] = 1.0 - cfg["alpha"]
    if not 0.0 < float(cfg["confidence_level"]) < 1.0:
        raise ValueError("confidence_level deve estar em (0, 1)")
    if cfg["top_n_tested"] is not None:
        cfg["top_n_tested"] = int(cfg["top_n_tested"])
        if cfg["top_n_tested"] < 2:
            raise ValueError("'top_n_tested' deve ser >= 2 (ou null para testar todos os modelos exibidos)")
    cfg["metric_labels"] = {**DEFAULT_METRIC_LABELS, **(cfg["metric_labels"] or {})}
    cfg["lower_is_better"] = list(cfg["lower_is_better"] or [])
    return cfg


# --------------------------------------------------------------------------- dados
def collect(results: dict, cfg: dict) -> tuple[list[str], dict]:
    """Retorna (ordem_dos_modelos_exibidos, {modelo: {metrica: {fold: valor}}}).

    Os valores ficam indexados pelo ID do fold (e não pela posição), para que o
    pareamento entre modelos seja sempre fold-a-fold, mesmo se algum fold falhou.
    """
    k = cfg["k"]
    datasets = {key.rpartition("/")[0] for key in results}
    if cfg["dataset"] is None and len(datasets) > 1:
        raise ValueError(
            f"O JSON tem vários datasets {sorted(datasets)}; defina 'dataset' no YAML."
        )

    values: dict[str, dict] = {}
    for key, payload in results.items():
        dataset, _, model = key.rpartition("/")
        if cfg["dataset"] is not None and dataset != cfg["dataset"]:
            continue
        if payload.get("failures"):
            _warn(f"{key}: há falhas registradas ({payload['failures']}); folds afetados podem faltar.")
        per_metric: dict[str, dict[str, float]] = {}
        for metric in cfg["metrics"]:
            name = f"{metric}@{k}"
            fold_vals: dict[str, float] = {}
            for fold, s in payload.get("metrics", {}).items():
                v = s.get(name)
                if v is None or not math.isfinite(v):
                    continue
                fold_vals[str(fold)] = float(v)
            if not fold_vals:
                _warn(f"{key}: '{name}' ausente em todos os folds")
            per_metric[metric] = fold_vals
        values[model] = per_metric

    if cfg["models"]:
        missing = [m for m in cfg["models"] if m not in values]
        if missing:
            raise ValueError(f"Modelos não encontrados: {missing}. Disponíveis: {list(values)}")
        order = list(cfg["models"])
    else:
        order = list(values)
    return order, values


# --------------------------------------------------------------------------- estatística
def summarize(x: np.ndarray, level: float, ci_method: str) -> dict:
    """Média, desvio padrão amostral (ddof=1) e IC da média (usados só no CSV).

    ci_method="t":  IC = média ± t_{(1+level)/2, n-1} · s/√n
    ci_method="nadeau_bengio": usa s·√(1/n + 1/(n-1)) no lugar de s/√n (corrige a
        dependência entre folds de k-fold; assume folds de mesmo tamanho).
    """
    n = int(len(x))
    mean = float(np.mean(x))
    if n < 2:
        return dict(n=n, mean=mean, std=float("nan"), ci_low=float("nan"), ci_high=float("nan"))
    sd = float(np.std(x, ddof=1))
    se = sd / math.sqrt(n)
    if ci_method == "nadeau_bengio":
        se = sd * math.sqrt(1.0 / n + 1.0 / (n - 1))
    half = float(sps.t.ppf(0.5 + level / 2.0, df=n - 1)) * se
    return dict(n=n, mean=mean, std=sd, ci_low=mean - half, ci_high=mean + half)


def wilcoxon_paired(a: np.ndarray, b: np.ndarray) -> dict:
    """Wilcoxon signed-rank bilateral sobre as diferenças pareadas a - b.

    * Diferenças nulas são descartadas (equivale a zero_method="wilcox").
    * W+ / W- = soma dos postos das diferenças positivas / negativas (direção do efeito).
    * p_min = menor p-valor bilateral atingível no teste exato = 2 / 2^n_eff.
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[~np.isclose(d, 0.0, atol=1e-12)]
    n_eff = int(d.size)
    if n_eff == 0:  # modelos idênticos nesse corte: nenhuma evidência de diferença
        return dict(p=1.0, n_eff=0, w_plus=0.0, w_minus=0.0, p_min=1.0)
    ranks = sps.rankdata(np.abs(d))
    p = float(sps.wilcoxon(d, alternative="two-sided", zero_method="wilcox", method="auto").pvalue)
    return dict(
        p=p,
        n_eff=n_eff,
        w_plus=float(ranks[d > 0].sum()),
        w_minus=float(ranks[d < 0].sum()),
        p_min=min(1.0, 2.0 ** (1 - n_eff)),
    )


def adjust_pvalues(pvals, alpha: float, method: str):
    """Ajusta p-valores para múltiplas comparações (controle do FWER em `alpha`).

    Retorna (p_ajustado, limiar_do_passo, posto), todos na ordem de entrada.
    * bonferroni: p_adj = min(1, m·p); limiar = alpha/m para todas.
    * holm (step-down): ordena p crescente; p_adj(i) = max_{j<=i} min(1, (m-j+1)·p(j)).
      O limiar do passo i é alpha/(m-i+1). Rejeita-se H0 quando p_adj < alpha.
      Vale sem hipótese de independência entre os testes.
    """
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    ranks = np.empty(m, dtype=int)
    ranks[order] = np.arange(1, m + 1)
    if method == "bonferroni":
        return np.minimum(1.0, p * m), np.full(m, alpha / m), ranks
    adj = np.empty(m)
    running = 0.0
    for pos, idx in enumerate(order):          # pos = 0-based; multiplicador = m - pos
        running = max(running, min(1.0, (m - pos) * p[idx]))
        adj[idx] = running
    return adj, alpha / (m - ranks + 1), ranks


def analyze_metric(metric: str, models: list[str], values: dict, cfg: dict) -> dict | None:
    k, alpha = cfg["k"], cfg["alpha"]
    sgn = -1.0 if metric in cfg["lower_is_better"] else 1.0

    # 1) médias exibidas: TODOS os modelos, cada um sobre os seus próprios folds
    avail = [m for m in models if values[m].get(metric)]
    if not avail:
        return None
    fold_sets = {m: set(values[m][metric]) for m in avail}
    if len({frozenset(v) for v in fold_sets.values()}) > 1:
        _warn(f"{metric}@{k}: modelos com conjuntos de folds diferentes; cada média usa os folds "
              f"disponíveis do próprio modelo (as médias da tabela podem não ser diretamente comparáveis).")
    summary = {
        m: summarize(np.array([values[m][metric][f] for f in sorted(fold_sets[m], key=_natural_key)]),
                     cfg["confidence_level"], cfg["ci_method"])
        for m in avail
    }
    best_overall = max(avail, key=lambda m: sgn * summary[m]["mean"])
    out = dict(metric=metric, summary=summary, best_overall=best_overall, tested=[], best=None,
               status={}, dominates=None, m_tests=0, folds=[], tests=[], rank_mean={})

    # 2) seleção por métrica: os top-N modelos de maior média (N = top_n_tested)
    ranked = sorted(avail, key=lambda m: sgn * summary[m]["mean"], reverse=True)   # estável
    out["rank_mean"] = {m: i + 1 for i, m in enumerate(ranked)}
    n_top = cfg["top_n_tested"]
    tested = ranked[:n_top] if n_top else ranked
    if len(tested) < 2:
        _warn(f"{metric}@{k}: menos de 2 modelos com dados; sem teste estatístico.")
        return out
    # folds comuns aos modelos testados
    common = sorted(set.intersection(*(fold_sets[m] for m in tested)), key=_natural_key)
    union = set.union(*(fold_sets[m] for m in tested))
    if len(common) < len(union):
        _warn(f"{metric}@{k}: teste usa apenas {len(common)} folds comuns aos modelos testados "
              f"(de {len(union)}); pareamento exige o mesmo conjunto de folds.")
    n = len(common)
    if n < 2:
        _warn(f"{metric}@{k}: {n} fold(s) comum(ns) aos modelos testados; sem teste estatístico.")
        return out
    data = {m: np.array([values[m][metric][f] for f in common]) for m in tested}
    best = max(tested, key=lambda m: sgn * float(np.mean(data[m])))
    out.update(tested=tested, best=best, folds=common)

    # 3) família de comparações + correção para múltiplos testes
    if cfg["comparison"] == "best_vs_all":
        pairs = [(best, o) for o in tested if o != best]
    else:
        pairs = list(combinations(tested, 2))
    m_tests = len(pairs)
    out["m_tests"] = m_tests

    raw = []
    for a, b in pairs:
        t = wilcoxon_paired(sgn * data[a], sgn * data[b])
        favored = a if t["w_plus"] > t["w_minus"] else (b if t["w_plus"] < t["w_minus"] else None)
        raw.append((a, b, t, favored))
    p_adj, thresholds, ranks = adjust_pvalues([r[2]["p"] for r in raw], alpha, cfg["correction"])

    rows = []
    for (a, b, t, favored), pa, th, rk in zip(raw, p_adj, thresholds, ranks):
        rows.append(dict(
            metric=metric, k=k, model_a=a, model_b=b, n_folds=n, n_eff=t["n_eff"],
            mean_diff=float(np.mean(data[a] - data[b])),
            w_plus=t["w_plus"], w_minus=t["w_minus"], favored=favored,
            p_value=t["p"], m_tests=m_tests, correction=cfg["correction"],
            rank_by_p=int(rk), p_adj=float(pa),
            alpha_step=float(th),                 # limiar do passo (informativo; decisão = p_adj < alpha)
            significant=bool(pa < alpha),
            min_possible_p=t["p_min"],
            can_reach_significance=bool(t["p_min"] < alpha),   # condição necessária (sem correção)
        ))
    out["tests"] = rows

    # 4) status de cada modelo testado em relação ao melhor: win / tie / loss
    vs_best = [r for r in rows if best in (r["model_a"], r["model_b"])]
    status: dict[str, str] = {}
    for r in vs_best:
        other = r["model_b"] if r["model_a"] == best else r["model_a"]
        if not r["significant"]:
            status[other] = "tie"
        elif r["favored"] == best:
            status[other] = "loss"
        else:
            status[other] = "tie"
            _warn(f"{metric}@{k}: '{other}' é significativamente melhor que '{best}' pelos postos de "
                  f"Wilcoxon, apesar de ter média menor; marcado como empate, revise manualmente.")
    out["dominates"] = bool(vs_best) and all(s == "loss" for s in status.values())
    status[best] = "win" if out["dominates"] else "tie"
    out["status"] = status

    # 5) checagem de viabilidade (poder mínimo do teste exato)
    for r in (r for r in rows if r["n_eff"] == 0):
        _warn(f"{metric}@{k}: '{r['model_a']}' e '{r['model_b']}' têm valores idênticos em todos os "
              f"folds (todas as diferenças = 0); p = 1 por construção. Confira se não é um artefato "
              f"(ex.: mesmo conjunto de candidatos em @{k}, métrica insensível à ordem).")
    informative = [r for r in rows if r["n_eff"] > 0]
    if informative:
        corr_name = CORRECTIONS[cfg["correction"]]
        smallest_pmin = min(r["min_possible_p"] for r in informative)
        if smallest_pmin * m_tests >= alpha:
            needed = math.floor(1 + math.log2(m_tests / alpha)) + 1
            _warn(f"{metric}@{k}: o menor p bilateral possível é {smallest_pmin:.4g}, mas a 1ª etapa do "
                  f"{corr_name} exige p < {alpha / m_tests:.4g} (m={m_tests}). NENHUMA comparação pode ser "
                  f"significativa (precisa de ≥ {needed} folds sem empates ou menos comparações). "
                  f"Os empates indicam só falta de poder, não equivalência.")
        else:
            needed = math.floor(1 + math.log2(1 / alpha)) + 1
            for r in (r for r in informative if not r["can_reach_significance"]):
                _warn(f"{metric}@{k}: {r['model_a']} vs {r['model_b']} tem n_eff={r['n_eff']}; "
                      f"p mínimo {r['min_possible_p']:.4g} ≥ alpha, então nunca seria significativo "
                      f"(precisa de ≥ {needed} folds sem empates).")
    return out


# --------------------------------------------------------------------------- saídas tabulares
def to_frames(analyses: dict, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    symbol = {"win": "win", "tie": "tie", "loss": "loss"}
    srows, trows = [], []
    for metric, a in analyses.items():
        for m, s in a["summary"].items():
            srows.append(dict(
                metric=metric, k=cfg["k"], model=m, n_folds=s["n"],
                mean=s["mean"], std=s["std"], ci_low=s["ci_low"], ci_high=s["ci_high"],
                confidence_level=cfg["confidence_level"], ci_method=cfg["ci_method"],
                rank_by_mean=a["rank_mean"].get(m),
                is_best_overall=(m == a["best_overall"]),
                tested=(m in a["tested"]),
                is_best_tested=(m == a["best"]),
                status=symbol.get(a["status"].get(m, ""), ""),
            ))
        trows.extend(a["tests"])
    return pd.DataFrame(srows), pd.DataFrame(trows)


# --------------------------------------------------------------------------- latex
def _escape(text: str) -> str:
    for old, new in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"),
                     ("&", r"\&"), ("#", r"\#"), ("$", r"\$")):
        text = text.replace(old, new)
    return text


def _sup(symbol: str) -> str:
    return rf"$^{{{symbol}}}$"


def _fmt_cell(s: dict | None, cfg: dict, bold: bool, status: str | None) -> str:
    if s is None:
        return "--"
    txt = f"{s['mean'] * cfg['multiplier']:.{cfg['decimals']}f}"
    if bold:
        txt = rf"\textbf{{{txt}}}"
    sym = {"win": cfg["symbol_win"], "tie": cfg["symbol_tie"]}.get(status or "")   # "loss": sem símbolo
    if sym:
        txt += _sup(sym)
    return txt


def _sorted_order(order: list[str], analyses: dict, cfg: dict) -> list[str]:
    if not cfg["sort_by"]:
        return order
    metric = cfg["sort_by"].partition("@")[0]
    a = analyses.get(metric)
    sgn = -1.0 if metric in cfg["lower_is_better"] else 1.0

    def score(m: str) -> float:
        s = a["summary"].get(m) if a else None
        return sgn * s["mean"] if s else float("-inf")

    return sorted(order, key=score, reverse=True)


def _legend(cfg: dict) -> str:
    corr = CORRECTIONS[cfg["correction"]]
    n_top = cfg["top_n_tested"]
    scope = (f"os {n_top} modelos de maior média de cada métrica" if n_top
             else "todos os modelos")
    parts = ["Valores: média entre folds"]
    if cfg["bold_best"]:
        parts.append("negrito: maior média da coluna")
    parts.append(
        f"teste entre {scope} (Wilcoxon pareado bilateral, correção de {corr}, "
        f"$\\alpha={cfg['alpha']:g}$): "
        f"{_sup(cfg['symbol_win'])} melhor modelo, significativamente superior aos demais testados; "
        f"{_sup(cfg['symbol_tie'])} sem diferença significativa em relação ao melhor"
    )
    if n_top:
        parts.append("sem símbolo: fora do conjunto testado ou significativamente inferior ao melhor")
    else:
        parts.append("sem símbolo: significativamente inferior ao melhor")
    return "; ".join(parts) + "."


def build_latex(order: list[str], analyses: dict, cfg: dict) -> str:
    order = _sorted_order(order, analyses, cfg)
    metrics, k = cfg["metrics"], cfg["k"]
    landscape = cfg["orientation"] == "landscape"
    env = "sidewaystable" if landscape else "table"

    L: list[str] = []
    L.append(rf"\begin{{{env}}}[{cfg['position']}]")
    L.append(r"\centering")
    L.append("\\" + cfg["font_size"])
    if cfg["tabcolsep"] is not None:
        L.append(rf"\setlength{{\tabcolsep}}{{{cfg['tabcolsep']}pt}}")
    if cfg["caption"]:
        L.append(rf"\caption{{{cfg['caption']}}}")
    if cfg["label"]:
        L.append(rf"\label{{{cfg['label']}}}")

    if cfg["fit_width"]:
        width = cfg["table_width"]
        if width == "auto":
            width = r"\textheight" if landscape else r"\textwidth"
        if cfg["fit_mode"] == "exact":
            L.append(rf"\resizebox{{{width}}}{{!}}{{%")
        else:
            L.append(rf"\begin{{adjustbox}}{{max width={width}}}")

    L.append(rf"\begin{{tabular}}{{{'l' + 'c' * len(metrics)}}}")
    L.append(r"\toprule")
    head = [_escape(cfg["model_header"])] + [
        _escape(f"{cfg['metric_labels'].get(m, m)}@{k}") for m in metrics
    ]
    L.append(" & ".join(head) + r" \\")
    L.append(r"\midrule")

    for model in order:
        cells = [_escape(cfg["model_labels"].get(model, model))]
        for metric in metrics:
            a = analyses.get(metric)
            s = a["summary"].get(model) if a else None
            bold = bool(cfg["bold_best"] and a and model == a["best_overall"])
            status = a["status"].get(model) if a else None
            cells.append(_fmt_cell(s, cfg, bold, status))
        L.append(" & ".join(cells) + r" \\")
    L.append(r"\bottomrule")

    if cfg["fit_width"] and cfg["fit_mode"] == "exact":
        L.append(r"\end{tabular}%")
        L.append("}")
    else:
        L.append(r"\end{tabular}")
        if cfg["fit_width"]:
            L.append(r"\end{adjustbox}")

    L.append(r"\par\smallskip")
    L.append(rf"{{\footnotesize {_legend(cfg)}}}")
    L.append(rf"\end{{{env}}}")
    return "\n".join(L) + "\n"


def _wrap_standalone(body: str, cfg: dict) -> str:
    extra = "\\usepackage{adjustbox}\n" if cfg["fit_width"] and cfg["fit_mode"] == "shrink" else ""
    return (
        "\\documentclass{article}\n"
        "\\usepackage[utf8]{inputenc}\n"
        "\\usepackage[T1]{fontenc}\n"
        "\\usepackage[margin=2cm]{geometry}\n"
        "\\usepackage{booktabs}\n"
        "\\usepackage{graphicx}\n"
        "\\usepackage{rotating}\n"
        "\\usepackage{amssymb}\n"
        f"{extra}"
        "\\begin{document}\n"
        f"{body}"
        "\\end{document}\n"
    )


# --------------------------------------------------------------------------- API
def run(results: dict, cfg: dict) -> tuple[str, pd.DataFrame, pd.DataFrame]:
    """Executa toda a análise. Retorna (latex, resumo_df, testes_df)."""
    cfg = validate_config({**DEFAULTS, **cfg})
    models, values = collect(results, cfg)

    analyses = {}
    for metric in cfg["metrics"]:
        a = analyze_metric(metric, models, values, cfg)
        if a is not None:
            analyses[metric] = a
    body = build_latex(models, analyses, cfg)
    latex = _wrap_standalone(body, cfg) if cfg["standalone"] else body
    summary_df, tests_df = to_frames(analyses, cfg)
    return latex, summary_df, tests_df


def export_table(results: dict, cfg: dict) -> str:
    return run(results, cfg)[0]


# --------------------------------------------------------------------------- cli
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("input", nargs="?", help="JSON de resultados (ou 'input' no YAML)")
    p.add_argument("-c", "--config", required=True, help="YAML de configuração")
    p.add_argument("-o", "--output", help="arquivo .tex de saída (ou 'output' no YAML)")
    args = p.parse_args()

    cfg = load_config(args.config)
    in_path = args.input or cfg["input"]
    if not in_path:
        p.error("informe o JSON na CLI ou 'input' no YAML")
    out_path = Path(args.output or cfg["output"])

    with open(in_path, encoding="utf-8") as f:
        results = json.load(f)

    latex, summary_df, tests_df = run(results, cfg)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(latex, encoding="utf-8")
    sum_path = Path(cfg["output_summary_csv"] or out_path.with_name(out_path.stem + "_resumo.csv"))
    tst_path = Path(cfg["output_tests_csv"] or out_path.with_name(out_path.stem + "_testes.csv"))
    summary_df.to_csv(sum_path, index=False)
    tests_df.to_csv(tst_path, index=False)
    print(f"Tabela: {out_path}\nResumo: {sum_path}\nTestes: {tst_path}")


if __name__ == "__main__":
    main()