"""Testes do solver de MCP (solve.py).

Tres baterias, em ordem de complexidade crescente:

1. Sistema linear: F(z) = A z - b com todas as variaveis livres. O MCP vira um
   sistema de equacoes (caso (i)/(ii) de Rutherford 2002, secao 2); a solucao
   deve bater com np.linalg.solve(A, b).

2. LCP pequeno com solucao conhecida: M semidefinida positiva e q construidos de
   forma que a solucao complementar z* seja conhecida de antemao.

3. Gabarito de transporte de Rutherford (o teste central). Os dados sao
   extraidos do PDF P1-jedc1999.pdf (notas de MCP, Figura 1). O MCP de transporte
   (Figura 4) e resolvido com solve_mcp e conferido, de forma INDEPENDENTE,
   contra o LP de transporte de Hitchcock-Koopmans resolvido com
   scipy.optimize.linprog: custo total, fluxos e precos (duais).

Roda sem pytest. Use: python3 tests/test_solve.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402
from scipy.optimize import linprog  # noqa: E402

from cge.solve import solve_mcp, solve_path  # noqa: E402


# ---------------------------------------------------------------------------
# Dados de transporte, transcritos do PDF P1-jedc1999.pdf (Figura 1).
# Plantas (capacidade A), mercados (demanda B), distancias DIST, frete F.
# Custo C_ij = F * DIST_ij / 1000 (em milhares de dolares por caixa).
# ---------------------------------------------------------------------------
PLANTS = ["SEATTLE", "SAN-DIEGO"]
MARKETS = ["NEW-YORK", "CHICAGO", "TOPEKA"]

A = np.array([325.0, 575.0])            # capacidade de cada planta
B = np.array([325.0, 300.0, 275.0])     # demanda de cada mercado

DIST = np.array([
    [2.5, 1.7, 1.8],   # SEATTLE  -> NEW-YORK, CHICAGO, TOPEKA
    [2.5, 1.8, 1.4],   # SAN-DIEGO-> NEW-YORK, CHICAGO, TOPEKA
])
FREIGHT = 90.0
C = FREIGHT * DIST / 1000.0   # custo de transporte por caixa


def _resolver_lp_transporte(demanda=None):
    """Resolve o LP de transporte com linprog e devolve fluxos, custo e duais.

    min sum_ij C_ij x_ij
    s.a. sum_j x_ij <= A_i   (oferta)
         sum_i x_ij >= B_j   (demanda)
         x >= 0

    `demanda` permite sobrescrever B (usado no teste de homotopia com demanda
    chocada); se None, usa o B de benchmark.

    Devolve (x_lp, custo_lp, w_lp, p_lp), com w_lp os precos de oferta (duais das
    restricoes de capacidade) e p_lp os precos de demanda (duais das de demanda),
    ambos em convencao de sinal positivo.
    """
    Bvec = B if demanda is None else np.asarray(demanda, dtype=float)
    n_i, n_j = len(PLANTS), len(MARKETS)
    n_var = n_i * n_j

    def idx(i, j):
        return i * n_j + j

    cost = np.zeros(n_var)
    for i in range(n_i):
        for j in range(n_j):
            cost[idx(i, j)] = C[i, j]

    # Restricoes <=: oferta (sum_j x_ij <= A_i) e demanda reescrita
    # (-sum_i x_ij <= -B_j), para o formato A_ub x <= b_ub do linprog.
    A_ub = []
    b_ub = []
    for i in range(n_i):
        row = np.zeros(n_var)
        for j in range(n_j):
            row[idx(i, j)] = 1.0
        A_ub.append(row)
        b_ub.append(A[i])
    for j in range(n_j):
        row = np.zeros(n_var)
        for i in range(n_i):
            row[idx(i, j)] = -1.0
        A_ub.append(row)
        b_ub.append(-Bvec[j])
    A_ub = np.array(A_ub)
    b_ub = np.array(b_ub)

    res = linprog(
        cost,
        A_ub=A_ub,
        b_ub=b_ub,
        bounds=[(0, None)] * n_var,
        method="highs",
    )
    assert res.success, f"linprog falhou: {res.message}"

    x_lp = res.x.reshape(n_i, n_j)
    custo_lp = float(res.fun)

    # Duais (multiplicadores de Lagrange das restricoes <=). No HiGHS, os
    # multiplicadores de A_ub <= b_ub vem em marginals.ineqlin, com sinal <= 0.
    marg = res.ineqlin.marginals
    w_lp = -marg[:n_i]            # preco de oferta de cada planta
    p_lp = -marg[n_i:n_i + n_j]   # preco de demanda de cada mercado
    return x_lp, custo_lp, w_lp, p_lp


# ---------------------------------------------------------------------------
# Teste 1: sistema linear (sanidade).
# ---------------------------------------------------------------------------
def test_sistema_linear():
    rng = np.random.default_rng(0)
    n = 6
    A_mat = rng.standard_normal((n, n)) + n * np.eye(n)  # bem condicionada
    b_vec = rng.standard_normal(n)
    z_ref = np.linalg.solve(A_mat, b_vec)

    def F(z):
        return A_mat @ z - b_vec

    # Todas as variaveis livres: o MCP e o proprio sistema linear.
    lower = np.full(n, -np.inf)
    upper = np.full(n, np.inf)
    res = solve_mcp(F, np.zeros(n), lower=lower, upper=upper, tol=1e-12)

    assert res.converged, f"nao convergiu: {res.message}"
    erro = np.max(np.abs(res.z - z_ref))
    assert erro < 1e-8, f"solucao linear diverge de solve(A,b): erro={erro:.3e}"


# ---------------------------------------------------------------------------
# Teste 2: LCP pequeno com solucao conhecida.
# ---------------------------------------------------------------------------
def test_lcp_solucao_conhecida():
    # Constroi M semidefinida positiva e escolhe z* com padrao complementar
    # conhecido. Em z* >0 exige F=0; em z*=0 exige F>=0.
    M = np.array([
        [2.0, 1.0, 0.0],
        [1.0, 2.0, 1.0],
        [0.0, 1.0, 2.0],
    ])
    # autovalores de M sao positivos (matriz tridiagonal diagonalmente dominante)
    assert np.all(np.linalg.eigvalsh(M) > 0)

    z_star = np.array([1.0, 0.0, 2.0])
    # Queremos: nas posicoes ativas (z*>0), (q + M z*)_i = 0  =>  q_i = -(M z*)_i.
    # Na posicao inativa (z*=0), basta (q + M z*)_i >= 0 (folga estrita).
    Mz = M @ z_star
    q = -Mz.copy()
    # posicao 1 e inativa (z*=0): solta a folga para um valor positivo.
    q[1] = -Mz[1] + 3.0   # garante F_1(z*) = 3 > 0

    # Confere que z_star de fato resolve o LCP construido.
    Fz = q + M @ z_star
    assert np.allclose(Fz * z_star, 0.0)           # complementaridade
    assert np.all(Fz >= -1e-12) and np.all(z_star >= 0)

    def F(z):
        return q + M @ z

    res = solve_mcp(F, np.ones(3), tol=1e-11)   # lower=0, upper=+inf por default
    assert res.converged, f"LCP nao convergiu: {res.message}"
    erro = np.max(np.abs(res.z - z_star))
    assert erro < 1e-7, f"LCP recuperou z errado: {res.z}, esperado {z_star}, erro={erro:.3e}"


# ---------------------------------------------------------------------------
# Teste 3: gabarito de transporte de Rutherford (o teste central).
# ---------------------------------------------------------------------------
def _montar_F_transporte():
    """Monta F(z) do MCP de transporte e o mapa de indices.

    Variaveis empilhadas em z: [x_00, x_01, x_02, x_10, x_11, x_12, w_0, w_1,
    p_0, p_1, p_2]. As condicoes (Figura 4 do PDF):
      PROFIT(i,j): w_i + c_ij - p_j  >= 0  perp  x_ij >= 0
      SUPPLY(i):   a_i - sum_j x_ij  >= 0  perp  w_i  >= 0
      DEMAND(j):   sum_i x_ij - b_j  >= 0  perp  p_j  >= 0
    """
    n_i, n_j = len(PLANTS), len(MARKETS)
    n_x = n_i * n_j

    def xidx(i, j):
        return i * n_j + j

    off_w = n_x
    off_p = n_x + n_i
    n_var = n_x + n_i + n_j

    def F(z):
        x = z[:n_x].reshape(n_i, n_j)
        w = z[off_w:off_w + n_i]
        p = z[off_p:off_p + n_j]
        out = np.empty(n_var)
        # PROFIT(i,j)
        for i in range(n_i):
            for j in range(n_j):
                out[xidx(i, j)] = w[i] + C[i, j] - p[j]
        # SUPPLY(i)
        for i in range(n_i):
            out[off_w + i] = A[i] - np.sum(x[i, :])
        # DEMAND(j)
        for j in range(n_j):
            out[off_p + j] = np.sum(x[:, j]) - B[j]
        return out

    return F, n_i, n_j, n_x, off_w, off_p, n_var


def test_transporte_rutherford():
    F, n_i, n_j, n_x, off_w, off_p, n_var = _montar_F_transporte()

    # Gabarito independente pelo LP.
    x_lp, custo_lp, w_lp, p_lp = _resolver_lp_transporte()

    # Ponto inicial estritamente positivo (warm start neutro).
    z0 = np.concatenate([
        np.full(n_x, 50.0),
        np.full(n_i, 0.1),
        np.full(n_j, 0.2),
    ])
    # Todas as variaveis com lower=0, upper=+inf (LCP). Cota estrita nos precos
    # nao e necessaria aqui (transporte e linear), mas o solver a aceitaria.
    res = solve_mcp(F, z0, tol=1e-10, max_iter=500)
    assert res.converged, f"MCP de transporte nao convergiu: {res.message}"

    z = res.z
    x_mcp = z[:n_x].reshape(n_i, n_j)
    w_mcp = z[off_w:off_w + n_i]
    p_mcp = z[off_p:off_p + n_j]
    custo_mcp = float(np.sum(C * x_mcp))

    # (a) Custo total: unico, deve bater com o LP.
    assert abs(custo_mcp - custo_lp) < 1e-6, (
        f"custo MCP={custo_mcp:.10f} difere do LP={custo_lp:.10f}"
    )

    # (b) Precos: determinados so a menos de uma constante (familia dual de 1
    # parametro; nem o MCP nem o LP fixam numerario aqui). Na pratica ambos os
    # solvers caem na solucao minimal (deslocamento s=0, ou seja w=0), entao
    # coincidem. Se algum dia divergirem por escolher outro ponto da familia, o
    # ramo abaixo valida o que e de fato invariante: custo reduzido nulo nos
    # arcos ativos e a estrutura relativa de precos (a menos de constante).
    precos_batem = (
        np.max(np.abs(w_mcp - w_lp)) < 1e-6
        and np.max(np.abs(p_mcp - p_lp)) < 1e-6
    )
    if not precos_batem:
        # Verificacao invariante a normalizacao: nos arcos com fluxo positivo,
        # vale p_j - w_i = c_ij em ambas as solucoes; o custo reduzido e nulo.
        for i in range(n_i):
            for j in range(n_j):
                if x_lp[i, j] > 1e-6:
                    cr_mcp = p_mcp[j] - w_mcp[i] - C[i, j]
                    assert abs(cr_mcp) < 1e-6, (
                        f"custo reduzido nao-nulo em arco ativo ({i},{j}): {cr_mcp:.3e}"
                    )
        # E a estrutura de precos relativos deve casar (diferenca constante).
        # Compara p contra p_lp a menos de uma constante aditiva comum.
        shift = np.mean((p_mcp - p_lp))
        assert np.max(np.abs((p_mcp - p_lp) - shift)) < 1e-6, (
            "estrutura relativa de precos do MCP nao casa com o LP"
        )
    else:
        assert np.max(np.abs(w_mcp - w_lp)) < 1e-6
        assert np.max(np.abs(p_mcp - p_lp)) < 1e-6

    # (c) Fluxos: comparar so se forem unicos. O transporte de Hitchcock pode ter
    # solucao primal degenerada/multipla. Testamos a viabilidade dos fluxos do
    # MCP (oferta e demanda atendidas) e, quando o LP tem solucao unica
    # (mesmo custo otimo), os fluxos devem coincidir; senao, documentamos.
    # Viabilidade do MCP:
    for i in range(n_i):
        assert np.sum(x_mcp[i, :]) <= A[i] + 1e-6, "MCP viola capacidade"
    for j in range(n_j):
        assert np.sum(x_mcp[:, j]) >= B[j] - 1e-6, "MCP nao atende demanda"

    # Os fluxos do MCP, levados ao LP, devem dar o mesmo custo otimo (logo sao
    # otimos para o primal). Isso e o comparavel sob possivel multiplicidade.
    assert abs(np.sum(C * x_mcp) - custo_lp) < 1e-6


# ---------------------------------------------------------------------------
# Teste 4: homotopia (solve_path) com choque parametrizado.
# ---------------------------------------------------------------------------
def test_homotopia_transporte():
    # Choque BALANCEADO ao longo de t: NEW-YORK sobe de 325 para 350 e TOPEKA
    # cai de 275 para 250, mantendo a demanda total = oferta total = 900. Um
    # choque que estoura a capacidade tornaria o transporte inviavel (precos de
    # demanda iriam a infinito), entao o choque preserva a viabilidade.
    F_base, n_i, n_j, n_x, off_w, off_p, n_var = _montar_F_transporte()
    B0 = B.copy()
    alvo = B0.copy()
    alvo[0] = 350.0
    alvo[2] = 250.0

    def F_de_t(t):
        Bt = (1 - t) * B0 + t * alvo

        def F(z):
            x = z[:n_x].reshape(n_i, n_j)
            w = z[off_w:off_w + n_i]
            p = z[off_p:off_p + n_j]
            out = np.empty(n_var)
            for i in range(n_i):
                for j in range(n_j):
                    out[i * n_j + j] = w[i] + C[i, j] - p[j]
            for i in range(n_i):
                out[off_w + i] = A[i] - np.sum(x[i, :])
            for j in range(n_j):
                out[off_p + j] = np.sum(x[:, j]) - Bt[j]
            return out

        return F

    z0 = np.concatenate([
        np.full(n_x, 50.0),
        np.full(n_i, 0.1),
        np.full(n_j, 0.2),
    ])
    res = solve_path(F_de_t, z0, n_steps=5, adaptativo=True, tol=1e-10, max_iter=500)
    assert res.converged, f"homotopia nao convergiu: {res.message}"

    # Confere contra o LP com a demanda chocada.
    x_lp, custo_lp, w_lp, p_lp = _resolver_lp_transporte(demanda=alvo)

    x_mcp = res.z[:n_x].reshape(n_i, n_j)
    custo_mcp = float(np.sum(C * x_mcp))
    assert abs(custo_mcp - custo_lp) < 1e-6, (
        f"homotopia: custo MCP={custo_mcp:.6f} != LP={custo_lp:.6f}"
    )


# ---------------------------------------------------------------------------
# Teste 5: Jacobiano de Phi vs diferencas finitas, com variavel de CAIXA.
# Pega erro de sinal/forma no Jacobiano de Phi que os solves nao pegam: o
# fallback Levenberg-Marquardt do solver mascara um Jacobiano errado, ainda
# convergindo. So a comparacao direta com diferencas finitas centrais expoe.
# Cobre os quatro tipos de variavel: livre, limite-inferior, caixa, fixa.
# ---------------------------------------------------------------------------
def test_jacobiano_phi_caixa():
    from cge import solve as S

    A = np.array([
        [2.0, 0.3, -0.1, 0.2],
        [0.1, 1.5, 0.4, 0.0],
        [-0.2, 0.5, 1.8, 0.3],
        [0.0, 0.1, 0.2, 1.0],
    ])
    b = np.array([-1.0, -0.5, -2.0, 0.7])

    def F(z):
        return A @ z + b

    JF_exact = A  # F linear: Jacobiano de F constante e igual a A (sem erro de FD)

    lower = np.array([-np.inf, 0.0, 0.0, 2.0])
    upper = np.array([np.inf, np.inf, 5.0, 2.0])
    z = np.array([0.7, 1.3, 2.5, 2.0])  # caixa (idx 2) interior; fixa (idx 3)

    free = np.isneginf(lower) & np.isposinf(upper)
    fixed = (lower == upper) & np.isfinite(lower)
    has_upper = np.isfinite(upper) & (~fixed)
    only_lower = (~free) & (~fixed) & (~has_upper)
    boxed = (~free) & (~fixed) & has_upper
    assert free[0] and only_lower[1] and boxed[2] and fixed[3], (
        "o teste precisa exercitar os quatro tipos de variavel"
    )

    Fz = F(z)
    J_an = S._jacobian_phi(
        JF_exact, z, Fz, lower, upper, free, fixed, only_lower, boxed, sparse=False
    )

    def Phi(zz):
        return S._phi_components(
            zz, F(zz), lower, upper, free, fixed, only_lower, boxed
        )

    h = 1e-6
    J_num = np.zeros((4, 4))
    for j in range(4):
        zp = z.copy(); zp[j] += h
        zm = z.copy(); zm[j] -= h
        J_num[:, j] = (Phi(zp) - Phi(zm)) / (2.0 * h)

    err = float(np.max(np.abs(J_an - J_num)))
    assert err < 1e-6, (
        f"Jacobiano analitico de Phi diverge das diferencas finitas: "
        f"max|dif|={err:.3e} (linha da variavel de caixa e a suspeita)"
    )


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
        except Exception as e:  # erro inesperado conta como falha
            falhas += 1
            print(f"  ERRO  {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - falhas}/{len(fns)} testes passaram")
    sys.exit(1 if falhas else 0)
