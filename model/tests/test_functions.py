"""Testes das funcoes economicas em forma de share calibrado (functions.py).

Verifica as propriedades que a teoria garante para CES/CD/Leontief calibrados
(Rutherford, mpsge.pdf p.92-96): replicacao do benchmark, homogeneidade,
exaustao de custo (adding-up), consistencia de Shephard, casos limite e a forma
aninhada NNCES.

Roda sem dependencias externas alem de numpy. Use:
    python3 tests/test_functions.py     (bloco __main__, sys.exit(1) em falha)
ou, se houver, python -m pytest.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402

from cge.functions import (  # noqa: E402
    custo_ces,
    demanda_ces,
    derivada_parcial,
    NestNode,
    Leaf,
    indice_preco,
    custo,
    demanda,
)

# Conjunto de elasticidades exercitado nos testes de nivel unico.
SIGMAS = [0.0, 0.5, 1.0, 2.0, 5.0]


def _dados_aleatorios(n, seed):
    """Gera (pibar, xbar) positivos e consistentes para n insumos."""
    rng = np.random.default_rng(seed)
    pibar = rng.uniform(0.3, 3.0, size=n)
    xbar = rng.uniform(0.5, 8.0, size=n)
    return pibar, xbar


def test_replicacao_benchmark():
    # Em pi=pibar, y=ybar: C==Cbar e demanda==xbar, para todo sigma.
    for sigma in SIGMAS:
        for seed in range(5):
            n = 4
            pibar, xbar = _dados_aleatorios(n, seed)
            Cbar = float((pibar * xbar).sum())
            pi = pibar.copy()  # benchmark

            C = custo_ces(pi, pibar, xbar, sigma)
            assert abs(C - Cbar) <= 1e-10 * Cbar, (
                f"sigma={sigma} seed={seed}: C={C} != Cbar={Cbar}"
            )

            x = demanda_ces(pi, pibar, xbar, sigma, y=1.0, ybar=1.0)
            assert np.allclose(x, xbar, rtol=1e-10, atol=1e-12), (
                f"sigma={sigma} seed={seed}: demanda {x} != xbar {xbar}"
            )


def test_homogeneidade():
    # C homogeneo grau 1 nos precos: C(lam*pi)=lam*C(pi).
    # Demanda homogenea grau 0: demanda(lam*pi)=demanda(pi).
    lam = 2.7
    for sigma in SIGMAS:
        for seed in range(5):
            n = 4
            pibar, xbar = _dados_aleatorios(n, seed)
            # preco fora do benchmark
            rng = np.random.default_rng(100 + seed)
            pi = pibar * rng.uniform(0.5, 2.0, size=n)

            C = custo_ces(pi, pibar, xbar, sigma)
            C_lam = custo_ces(lam * pi, pibar, xbar, sigma)
            assert abs(C_lam - lam * C) <= 1e-10 * (lam * C), (
                f"sigma={sigma} seed={seed}: C(lam*pi)={C_lam} != lam*C={lam * C}"
            )

            x = demanda_ces(pi, pibar, xbar, sigma)
            x_lam = demanda_ces(lam * pi, pibar, xbar, sigma)
            assert np.allclose(x_lam, x, rtol=1e-10, atol=1e-12), (
                f"sigma={sigma} seed={seed}: demanda nao e grau 0"
            )


def test_exaustao_de_custo():
    # Adding-up: sum_i pi_i*x_i(pi) == C(pi)*(y/ybar).
    for sigma in SIGMAS:
        for seed in range(5):
            n = 5
            pibar, xbar = _dados_aleatorios(n, seed)
            rng = np.random.default_rng(200 + seed)
            pi = pibar * rng.uniform(0.4, 2.5, size=n)
            y, ybar = 1.7, 1.0

            C = custo_ces(pi, pibar, xbar, sigma)
            x = demanda_ces(pi, pibar, xbar, sigma, y=y, ybar=ybar)
            gasto = float((pi * x).sum())
            esperado = C * (y / ybar)
            assert abs(gasto - esperado) <= 1e-9 * esperado, (
                f"sigma={sigma} seed={seed}: gasto={gasto} != C*(y/ybar)={esperado}"
            )


def test_shephard():
    # Lema de Shephard: x_i(pi) == dC/dpi_i (diferencas finitas), sigma != 0.
    # (Leontief tem demanda em escada nos vertices; a derivada classica nao se
    #  aplica nos pontos de quina, entao fica de fora deste teste.)
    for sigma in [0.5, 1.0, 2.0, 5.0]:
        for seed in range(5):
            n = 4
            pibar, xbar = _dados_aleatorios(n, seed)
            rng = np.random.default_rng(300 + seed)
            pi = pibar * rng.uniform(0.5, 2.0, size=n)

            x = demanda_ces(pi, pibar, xbar, sigma, y=1.0, ybar=1.0)

            def C_de_pi(p, sigma=sigma, pibar=pibar, xbar=xbar):
                return custo_ces(p, pibar, xbar, sigma)

            grad = np.array(
                [derivada_parcial(C_de_pi, pi, i, h=1e-6) for i in range(n)]
            )
            assert np.allclose(x, grad, rtol=1e-5, atol=1e-7), (
                f"sigma={sigma} seed={seed}: Shephard falha\n x={x}\n dC={grad}"
            )


def test_limite_leontief():
    # Leontief (sigma=0): demanda invariante a preco; escala so com y.
    n = 4
    pibar, xbar = _dados_aleatorios(n, seed=7)
    x_bench = demanda_ces(pibar, pibar, xbar, 0.0, y=1.0, ybar=1.0)
    rng = np.random.default_rng(7)
    pi = pibar * rng.uniform(0.3, 3.0, size=n)
    x_choque = demanda_ces(pi, pibar, xbar, 0.0, y=1.0, ybar=1.0)
    assert np.allclose(x_bench, x_choque, rtol=1e-12, atol=1e-14), (
        "Leontief: demanda mudou com o preco"
    )
    # e escala linear com y
    x_2y = demanda_ces(pi, pibar, xbar, 0.0, y=2.0, ybar=1.0)
    assert np.allclose(x_2y, 2.0 * x_choque, rtol=1e-12), (
        "Leontief: demanda nao escala linear com y"
    )


def test_limite_cobb_douglas():
    # Cobb-Douglas (sigma=1): shares de gasto pi_i*x_i/C constantes = theta_i.
    n = 5
    pibar, xbar = _dados_aleatorios(n, seed=9)
    Cbar = float((pibar * xbar).sum())
    theta = (pibar * xbar) / Cbar
    for seed in range(5):
        rng = np.random.default_rng(400 + seed)
        pi = pibar * rng.uniform(0.3, 3.0, size=n)
        C = custo_ces(pi, pibar, xbar, 1.0)
        x = demanda_ces(pi, pibar, xbar, 1.0, y=1.0, ybar=1.0)
        shares = (pi * x) / C
        assert np.allclose(shares, theta, rtol=1e-10, atol=1e-12), (
            f"Cobb-Douglas seed={seed}: shares {shares} != theta {theta}"
        )


def test_sigma_proximo_de_um():
    # Continuidade: sigma muito perto de 1 cai no ramo Cobb-Douglas sem estourar,
    # e o resultado fica proximo do Cobb-Douglas exato.
    n = 4
    pibar, xbar = _dados_aleatorios(n, seed=11)
    rng = np.random.default_rng(11)
    pi = pibar * rng.uniform(0.5, 2.0, size=n)
    C_um = custo_ces(pi, pibar, xbar, 1.0)
    C_quase = custo_ces(pi, pibar, xbar, 1.0 + 1e-9)
    assert np.isfinite(C_quase), "custo estourou perto de sigma=1"
    assert abs(C_quase - C_um) <= 1e-6 * C_um, (
        f"descontinuidade em sigma~1: {C_quase} vs {C_um}"
    )


def _arvore_dois_niveis():
    """Monta um nest de 2 niveis: topo gamma sobre {A(sigmaA), B(sigmaB)}."""
    pibar = {"a1": 1.2, "a2": 0.8, "b1": 2.0, "b2": 0.5}
    xbar = {"a1": 3.0, "a2": 5.0, "b1": 1.0, "b2": 4.0}
    A = NestNode(0.5, [Leaf("a1", pibar["a1"], xbar["a1"]),
                       Leaf("a2", pibar["a2"], xbar["a2"])], "A")
    B = NestNode(3.0, [Leaf("b1", pibar["b1"], xbar["b1"]),
                       Leaf("b2", pibar["b2"], xbar["b2"])], "B")
    top = NestNode(2.0, [A, B], "top")
    return top, pibar, xbar


def test_nnces_replicacao():
    # NNCES em pi=pibar replica o benchmark: custo=Cbar, demanda=xbar, indices=1.
    top, pibar, xbar = _arvore_dois_niveis()
    pi_bench = dict(pibar)
    Cbar = sum(pibar[n] * xbar[n] for n in pibar)

    assert abs(indice_preco(top, pi_bench) - 1.0) <= 1e-12, "indice topo != 1"
    assert abs(custo(top, pi_bench) - Cbar) <= 1e-10 * Cbar, "custo != Cbar"

    d = demanda(top, pi_bench, y=1.0, ybar=1.0)
    for nome, q in xbar.items():
        assert abs(d[nome] - q) <= 1e-10 * q, (
            f"NNCES nao replica xbar[{nome}]: {d[nome]} != {q}"
        )


def test_nnces_homogeneidade():
    # Demandas NNCES homogeneas grau 0; custo homogeneo grau 1.
    top, pibar, xbar = _arvore_dois_niveis()
    rng = np.random.default_rng(13)
    pi = {n: pibar[n] * float(rng.uniform(0.5, 2.0)) for n in pibar}
    lam = 3.3
    pi_lam = {n: lam * pi[n] for n in pi}

    d = demanda(top, pi, y=1.0, ybar=1.0)
    d_lam = demanda(top, pi_lam, y=1.0, ybar=1.0)
    for nome in pibar:
        assert abs(d_lam[nome] - d[nome]) <= 1e-10 * abs(d[nome]) + 1e-12, (
            f"NNCES demanda nao e grau 0 em {nome}: {d_lam[nome]} vs {d[nome]}"
        )

    C = custo(top, pi)
    C_lam = custo(top, pi_lam)
    assert abs(C_lam - lam * C) <= 1e-10 * (lam * C), (
        f"NNCES custo nao e grau 1: {C_lam} vs {lam * C}"
    )


def test_nnces_adding_up():
    # Exaustao de custo na arvore: sum_folhas pi_i*x_i == custo(top)*(y/ybar).
    top, pibar, xbar = _arvore_dois_niveis()
    rng = np.random.default_rng(17)
    pi = {n: pibar[n] * float(rng.uniform(0.4, 2.5)) for n in pibar}
    y, ybar = 1.4, 1.0
    d = demanda(top, pi, y=y, ybar=ybar)
    gasto = sum(pi[n] * d[n] for n in pi)
    esperado = custo(top, pi) * (y / ybar)
    assert abs(gasto - esperado) <= 1e-9 * esperado, (
        f"NNCES adding-up falha: gasto={gasto} != {esperado}"
    )


def _arvore_tres_niveis():
    """Arvore de 3 niveis (estilo producao): Y{ KLE{ VA{k,l}, e }, MAT{m1,m2} }.

    Todos os nodos com elasticidade CES suave (nem 0 nem 1) para exercitar a
    recursao inteira de indice_preco e _acumula_demanda sem cair nos ramos
    Leontief/Cobb-Douglas (esses ja sao cobertos no nivel unico).
    """
    pibar = {"k": 1.0, "l": 1.0, "e": 1.5, "m1": 0.8, "m2": 1.2}
    xbar = {"k": 4.0, "l": 6.0, "e": 2.0, "m1": 5.0, "m2": 3.0}
    va = NestNode(0.4, [Leaf("k", pibar["k"], xbar["k"]),
                        Leaf("l", pibar["l"], xbar["l"])], "VA")
    kle = NestNode(0.8, [va, Leaf("e", pibar["e"], xbar["e"])], "KLE")
    mat = NestNode(1.5, [Leaf("m1", pibar["m1"], xbar["m1"]),
                         Leaf("m2", pibar["m2"], xbar["m2"])], "MAT")
    top = NestNode(2.0, [kle, mat], "Y")
    return top, pibar, xbar


def test_nnces_shephard():
    # Shephard no agregado, em arvore de 3 niveis: a demanda de cada folha deve
    # igualar d custo / d pi_folha (y=ybar=1). Teste forte e independente do nucleo
    # recursivo: amarra indice_preco e _acumula_demanda, pegando erro de sinal ou
    # expoente em qualquer um dos dois (a verificacao adversarial apontou que a
    # cobertura do NNCES dependia so do adding-up).
    top, pibar, xbar = _arvore_tres_niveis()
    rng = np.random.default_rng(23)
    pi = {n: pibar[n] * float(rng.uniform(0.6, 1.8)) for n in pibar}
    dem = demanda(top, pi, y=1.0, ybar=1.0)
    h = 1e-6
    for nome in pibar:
        pip = dict(pi); pip[nome] += h
        pim = dict(pi); pim[nome] -= h
        dC = (custo(top, pip) - custo(top, pim)) / (2.0 * h)
        assert abs(dC - dem[nome]) <= 1e-5 * max(1.0, abs(dem[nome])), (
            f"Shephard NNCES (3 niveis) falha em {nome}: dC={dC}, dem={dem[nome]}"
        )


def test_sigma_negativo_rejeitado():
    # Guarda contra erro silencioso de calibracao: sigma<0 e economicamente
    # invalido (demanda com inclinacao positiva no proprio preco) e deve falhar
    # alto, nao passar silencioso ate o solver divergir.
    import cge.functions as f

    def rejeita(fn):
        try:
            fn()
        except ValueError:
            return True
        return False

    assert rejeita(lambda: f.custo_ces([1.0, 1.0], [1.0, 1.0], [2.0, 3.0], -0.5)), \
        "custo_ces deveria rejeitar sigma<0"
    assert rejeita(lambda: f.demanda_ces([1.0, 1.0], [1.0, 1.0], [2.0, 3.0], -0.5)), \
        "demanda_ces deveria rejeitar sigma<0"
    assert rejeita(lambda: NestNode(-0.3, [Leaf("a", 1.0, 1.0)], "x")), \
        "NestNode deveria rejeitar sigma<0"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    falhas = 0
    for fn in fns:
        try:
            fn()
            print(f"  ok   {fn.__name__}")
        except AssertionError as e:
            falhas += 1
            print(f"  FALHA {fn.__name__}: {e}")
        except Exception as e:  # erro inesperado tambem reprova
            falhas += 1
            print(f"  ERRO  {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - falhas}/{len(fns)} testes passaram")
    sys.exit(1 if falhas else 0)
