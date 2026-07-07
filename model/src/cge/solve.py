"""Solver de MCP (Mixed Complementarity Problem) em Python puro.

Resolve o problema de complementaridade mista

    F(z) - w + v = 0,   l <= z <= u,   w >= 0,   v >= 0,
    w^T (z - l) = 0,     v^T (u - z) = 0,

sem GAMS nem PATH. Cobre os casos da secao 2 de Rutherford (2002), notas de MCP
para Econ 6433: sistema linear/nao linear (variavel livre), LCP e NCP (l=0,
u=+inf) e variavel fixa (l=u, tipica de numerario).

Estrategia numerica (formulacao-mcp.md secoes 4 e 7; LACUNA 3 do blueprint, que
sinaliza que nenhuma fonte da pasta da o algoritmo numerico):

- Reformulacao por funcao de Fischer-Burmeister: phi(a, b) = a + b - sqrt(a^2 + b^2),
  com phi(a, b) = 0 se e so se a >= 0, b >= 0, a*b = 0. O sistema Phi(z) = 0 e
  resolvido por Newton semismooth. Referencias da literatura padrao de
  complementaridade (nao da pasta de origem): Fischer (1992); Facchinei e Pang,
  "Finite-Dimensional Variational Inequalities and Complementarity Problems"
  (2003), cap. 9; De Luca, Facchinei e Kanzow (1996) para a globalizacao por
  merit function 0.5*||Phi||^2 com busca de linha de Armijo.

- Jacobiano de Phi por diferencas finitas (a fonte valoriza derivada exata, mas
  o blueprint registra diferencas finitas como alternativa aceita). Suporte
  esparso opcional via scipy.sparse + spsolve; denso por padrao.

- Salvaguardas: projetar z dentro de [l, u] a cada passo; cota inferior estrita
  positiva onde aplicavel, para evitar que preco^(-sigma) exploda (notas de MCP
  p.9, P.LO=0.001; formulacao-mcp.md secao 4).

Sem dependencias alem de numpy e scipy.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence, Union

import numpy as np


# Tipo do mapeamento F: recebe um vetor z (np.ndarray) e devolve F(z) (np.ndarray).
MapF = Callable[[np.ndarray], np.ndarray]


class MCPResult:
    """Resultado de uma resolucao de MCP.

    Atributos:
        z: solucao (np.ndarray).
        converged: True se o residuo ||Phi|| caiu abaixo da tolerancia.
        iterations: numero de iteracoes de Newton executadas.
        residual: residuo final ||Phi(z)||_2.
        message: descricao do criterio de parada.
    """

    def __init__(
        self,
        z: np.ndarray,
        converged: bool,
        iterations: int,
        residual: float,
        message: str = "",
    ) -> None:
        self.z = z
        self.converged = converged
        self.iterations = iterations
        self.residual = residual
        self.message = message

    def __getitem__(self, key: str):
        # Acesso estilo dict, para quem preferir result["z"].
        return getattr(self, key)

    def __repr__(self) -> str:
        return (
            f"MCPResult(converged={self.converged}, iterations={self.iterations}, "
            f"residual={self.residual:.3e}, message={self.message!r})"
        )


def _fischer_burmeister(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Funcao de Fischer-Burmeister phi(a, b) = a + b - sqrt(a^2 + b^2).

    Vale phi(a, b) = 0 se e so se a >= 0, b >= 0 e a*b = 0. E a base da
    reformulacao do NCP como sistema de equacoes (semi)diferenciaveis.
    """
    return a + b - np.sqrt(a * a + b * b)


def _phi_components(
    z: np.ndarray,
    Fz: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    free: np.ndarray,
    fixed: np.ndarray,
    only_lower: np.ndarray,
    boxed: np.ndarray,
) -> np.ndarray:
    """Avalia Phi(z) componente a componente, dado F(z).

    Tipos de variavel:
    - livre (l=-inf, u=+inf):            Phi_i = F_i(z).
    - fixa (l=u, numerario):             Phi_i = z_i - l_i.
    - limite inferior, sem superior:     Phi_i = phi(z_i - l_i, F_i(z)).
    - limite inferior e superior finitos: forma de caixa do FB aninhado
      Phi_i = phi( z_i - l_i, -phi(u_i - z_i, -F_i(z)) ).

    A forma de caixa aninhada e a usada por Billups (1995) e Munson et al.
    (2001) para estender Fischer-Burmeister a variaveis com limites duplos:
    o FB externo trata o limite inferior; o FB interno, sobre -F, trata o
    superior. Documentada aqui por nao constar da pasta de origem (LACUNA 3).
    """
    out = np.empty_like(z, dtype=float)
    if np.any(only_lower):
        out[only_lower] = _fischer_burmeister(
            z[only_lower] - lower[only_lower], Fz[only_lower]
        )
    if np.any(boxed):
        inner = _fischer_burmeister(upper[boxed] - z[boxed], -Fz[boxed])
        out[boxed] = _fischer_burmeister(z[boxed] - lower[boxed], -inner)
    if np.any(free):
        out[free] = Fz[free]
    if np.any(fixed):
        out[fixed] = z[fixed] - lower[fixed]
    return out


def _jacobian_F_fd(F: MapF, z: np.ndarray, Fz: np.ndarray, eps: float) -> np.ndarray:
    """Jacobiano de F por diferencas finitas progressivas (F e suave).

    Coluna j obtida perturbando z_j por h_j = eps * max(1, |z_j|).
    """
    n = z.size
    JF = np.zeros((n, n), dtype=float)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for j in range(n):
            h = eps * max(1.0, abs(z[j]))
            z_pert = z.copy()
            z_pert[j] += h
            JF[:, j] = (np.asarray(F(z_pert), dtype=float).reshape(-1) - Fz) / h
    return JF


def _jacobian_phi(
    JF: np.ndarray,
    z: np.ndarray,
    Fz: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    free: np.ndarray,
    fixed: np.ndarray,
    only_lower: np.ndarray,
    boxed: np.ndarray,
    sparse: bool,
):
    """Jacobiano (elemento da generalizada) de Phi, montado por regra da cadeia.

    O Jacobiano de F (JF) vem por diferencas finitas, pois F e suave; a parte de
    Fischer-Burmeister, que e apenas semidiferenciavel, e montada analiticamente
    para nao envenenar o sistema perto do kink (a = b = 0).

    Para Phi_i = phi(a_i, F_i) com a_i = z_i - l_i e r_i = sqrt(a_i^2 + F_i^2):
        linha_i = (1 - a_i/r_i) e_i + (1 - F_i/r_i) JF_i,   se r_i > 0,
        linha_i = (1 - g) e_i + (1 - h) JF_i,               se r_i = 0,
    com (g, h) subgradiente de norma <= 1; usamos g = h = 1/sqrt(2)
    (De Luca, Facchinei e Kanzow, 1996). Caixa por regra da cadeia analoga sobre
    o FB aninhado. Livre: linha = JF_i. Fixa: linha = e_i.
    """
    n = z.size
    J = JF.copy()
    eye = np.eye(n)
    sqrt2_inv = 1.0 / np.sqrt(2.0)

    # Variaveis com limite inferior, sem superior.
    idxs = np.where(only_lower)[0]
    for i in idxs:
        a = z[i] - lower[i]
        b = Fz[i]
        r = np.hypot(a, b)
        if r > 1e-12:
            da, db = 1.0 - a / r, 1.0 - b / r
        else:
            da, db = 1.0 - sqrt2_inv, 1.0 - sqrt2_inv
        J[i, :] = da * eye[i, :] + db * JF[i, :]

    # Variaveis de caixa: FB externo sobre (a, -inner), inner = phi(u-z, -F).
    idxs = np.where(boxed)[0]
    for i in idxs:
        a = z[i] - lower[i]
        c = upper[i] - z[i]
        # inner = phi(c, -F) = c - F - sqrt(c^2 + F^2)
        ri = np.hypot(c, Fz[i])
        if ri > 1e-12:
            dinner_dz = -1.0 - (-c / ri)        # d inner / d z_i (parte direta)
            # inner = c - F - sqrt(c^2 + F^2); d inner / d F = -1 - F/ri.
            dinner_dF = -1.0 - (Fz[i] / ri)     # d inner / d F_i
        else:
            dinner_dz = -1.0 + sqrt2_inv
            dinner_dF = -1.0 + sqrt2_inv
        inner = c - Fz[i] - ri
        # externo: phi(a, -inner), arg2 = -inner
        ro = np.hypot(a, inner)
        if ro > 1e-12:
            dphi_da = 1.0 - a / ro
            dphi_darg2 = 1.0 - (-inner) / ro
        else:
            dphi_da = 1.0 - sqrt2_inv
            dphi_darg2 = 1.0 - sqrt2_inv
        # arg2 = -inner; d(arg2)/dz_i = -dinner_dz; d(arg2)/dF = -dinner_dF
        di = dphi_da * 1.0 + dphi_darg2 * (-dinner_dz)   # parte direta em z_i
        dF = dphi_darg2 * (-dinner_dF)                   # parte via F
        J[i, :] = di * eye[i, :] + dF * JF[i, :]

    # Variaveis fixas: linha = e_i.
    idxs = np.where(fixed)[0]
    for i in idxs:
        J[i, :] = eye[i, :]

    # Livres ja estao corretas (J = JF nessas linhas).

    if sparse:
        from scipy import sparse as sp

        return sp.csc_matrix(J)
    return J


def _solve_linear_system(J, rhs, sparse: bool) -> np.ndarray:
    """Resolve J d = rhs. Usa spsolve no caso esparso; fallback lstsq se singular."""
    if sparse:
        from scipy.sparse.linalg import spsolve

        try:
            d = spsolve(J, rhs)
            if np.all(np.isfinite(d)):
                return np.asarray(d).reshape(-1)
        except Exception:
            pass
        # Fallback denso por minimos quadrados quando o sistema esparso falha.
        d, *_ = np.linalg.lstsq(J.toarray(), rhs, rcond=None)
        return d

    try:
        return np.linalg.solve(J, rhs)
    except np.linalg.LinAlgError:
        d, *_ = np.linalg.lstsq(J, rhs, rcond=None)
        return d


def _project(z: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """Projeta z na caixa [lower, upper] (clip elemento a elemento)."""
    return np.minimum(np.maximum(z, lower), upper)


def solve_mcp(
    F: MapF,
    z0: Sequence[float],
    lower: Optional[Sequence[float]] = None,
    upper: Optional[Sequence[float]] = None,
    tol: float = 1e-9,
    max_iter: int = 200,
    fd_eps: float = 1e-7,
    sparse: bool = False,
    armijo_beta: float = 0.5,
    armijo_sigma: float = 1e-4,
    max_linesearch: int = 40,
    strict_lower: Optional[Sequence[float]] = None,
    verbose: bool = False,
) -> MCPResult:
    """Resolve 0 <= F(z) perp z com limites caixa l <= z <= u.

    Argumentos:
        F: mapeamento F(z) -> R^n. Deve aceitar e devolver np.ndarray 1D.
        z0: ponto inicial (warm start).
        lower: limites inferiores. Default 0 para todas as variaveis.
            Use -inf para variavel LIVRE; lower[i] == upper[i] fixa a variavel
            (numerario).
        upper: limites superiores. Default +inf.
        tol: tolerancia sobre o residuo ||Phi(z)||_2 para declarar convergencia.
        max_iter: maximo de iteracoes de Newton.
        fd_eps: passo relativo das diferencas finitas do jacobiano.
        sparse: se True, monta o jacobiano em scipy.sparse e resolve com spsolve.
        armijo_beta: fator de reducao do passo na busca de linha (0 < beta < 1).
        armijo_sigma: constante da condicao de Armijo (0 < sigma < 1).
        max_linesearch: maximo de reducoes do passo por iteracao.
        strict_lower: cota inferior estrita opcional, aplicada DEPOIS da projecao
            (ex.: precos >= 1e-6 para nao explodir preco^(-sigma); secao 4 da
            formulacao). Vetor do tamanho de z ou None.
        verbose: imprime o residuo a cada iteracao.

    Retorna:
        MCPResult com z, converged, iterations, residual, message.

    A merit function e theta(z) = 0.5 * ||Phi(z)||^2. O passo de Newton resolve
    J(z) d = -Phi(z); a busca de linha de Armijo garante decrescimo de theta. A
    cada iteracao z e projetado na caixa (salvaguarda).
    """
    z = np.asarray(z0, dtype=float).reshape(-1).copy()
    n = z.size

    if lower is None:
        lower = np.zeros(n, dtype=float)
    else:
        lower = np.asarray(lower, dtype=float).reshape(-1).copy()
    if upper is None:
        upper = np.full(n, np.inf, dtype=float)
    else:
        upper = np.asarray(upper, dtype=float).reshape(-1).copy()

    if lower.size != n or upper.size != n:
        raise ValueError("lower e upper devem ter o mesmo tamanho de z0")
    if np.any(lower > upper):
        raise ValueError("lower nao pode exceder upper em nenhuma componente")

    # Classificacao por tipo de variavel.
    free = np.isneginf(lower) & np.isposinf(upper)
    fixed = (lower == upper) & np.isfinite(lower)
    has_upper = np.isfinite(upper) & (~fixed)
    only_lower = (~free) & (~fixed) & (~has_upper)
    boxed = (~free) & (~fixed) & has_upper

    if strict_lower is not None:
        strict_lower = np.asarray(strict_lower, dtype=float).reshape(-1)
        if strict_lower.size != n:
            raise ValueError("strict_lower deve ter o mesmo tamanho de z0")

    def clamp(v: np.ndarray) -> np.ndarray:
        v = _project(v, lower, upper)
        if strict_lower is not None:
            v = np.maximum(v, strict_lower)
        # Variaveis fixas ficam exatamente no valor fixado.
        if np.any(fixed):
            v[fixed] = lower[fixed]
        return v

    def eval_F_Phi(zz):
        """Avalia F(zz) e Phi(zz) de uma vez (Phi depende de F)."""
        Fzz = np.asarray(F(zz), dtype=float).reshape(-1)
        Phizz = _phi_components(
            zz, Fzz, lower, upper, free, fixed, only_lower, boxed
        )
        return Fzz, Phizz

    z = clamp(z)
    Fz, Phi_z = eval_F_Phi(z)
    theta = 0.5 * float(Phi_z @ Phi_z)
    residual = float(np.linalg.norm(Phi_z))

    if verbose:
        print(f"  iter 0: ||Phi|| = {residual:.6e}")

    if residual <= tol:
        return MCPResult(z, True, 0, residual, "convergiu no ponto inicial")

    # Parametro de amortecimento de Levenberg-Marquardt. A direcao resolve
    # (J^T J + mu I) d = -J^T Phi, sempre de descida para a merit function e bem
    # definida mesmo com J singular (caso comum perto do kink de
    # Fischer-Burmeister, onde a = b = 0 e o jacobiano e apenas semidiferenciavel).
    # Referencias: De Luca, Facchinei e Kanzow (1996); Facchinei e Pang (2003),
    # cap. 9. O passo de Newton puro corresponde a mu -> 0.
    lm_mu = 1e-8

    for it in range(1, max_iter + 1):
        JF = _jacobian_F_fd(F, z, Fz, fd_eps)
        J = _jacobian_phi(
            JF, z, Fz, lower, upper, free, fixed, only_lower, boxed, sparse
        )

        if sparse:
            Jd = J.toarray()
        else:
            Jd = J
        # Salvaguarda: entradas nao finitas do jacobiano (raras, vindas do FD de F
        # em configuracoes mal escaladas) viram 0, subgradiente seguro.
        if not np.all(np.isfinite(Jd)):
            Jd = np.where(np.isfinite(Jd), Jd, 0.0)
        # Overflow/invalid pontuais na algebra de Newton/LM aparecem em
        # configuracoes mal escaladas; resultados sao filtrados por finitude e por
        # Armijo, entao suprimimos esses avisos benignos.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            grad = Jd.T @ Phi_z   # gradiente de theta = 0.5||Phi||^2
            JTJ = Jd.T @ Jd        # reaproveitado em todas as tentativas de LM

        # Estrategia de duas vias por iteracao:
        # 1. Direcao semismooth de Newton: J d = -Phi (minimo-norma via lstsq se
        #    J singular). Da convergencia local quadratica perto da solucao.
        # 2. Se a de Newton nao for descida suficiente, cai para
        #    Levenberg-Marquardt sobre a merit function: (J^T J + mu I) d = -J^T Phi,
        #    sempre de descida e bem definida (De Luca-Facchinei-Kanzow 1996).
        accepted = False
        z_new = z
        Fz_new = Fz
        Phi_new = Phi_z
        theta_new = theta
        step = 0.0

        # Candidatos de direcao, em ordem de preferencia.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            d_newton, *_ = np.linalg.lstsq(Jd, -Phi_z, rcond=None)
        direcoes = []
        if np.all(np.isfinite(d_newton)) and float(grad @ d_newton) < 0:
            direcoes.append(d_newton)

        for tentativa in range(max_linesearch):
            if tentativa < len(direcoes):
                d = direcoes[tentativa]
            else:
                # Direcao de Levenberg-Marquardt com mu corrente.
                with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                    H = JTJ + lm_mu * np.eye(n)
                    d = _solve_linear_system(H, -grad, sparse=False)
                if (not np.all(np.isfinite(d))) or float(grad @ d) >= 0:
                    lm_mu *= 10.0
                    continue

            slope = float(grad @ d)

            # Busca de linha de Armijo sobre theta(z) = 0.5 ||Phi(z)||^2.
            inner_step = 1.0
            inner_ok = False
            for _ in range(max_linesearch):
                cand = clamp(z + inner_step * d)
                Fz_cand, Phi_cand = eval_F_Phi(cand)
                theta_cand = 0.5 * float(Phi_cand @ Phi_cand)
                if theta_cand <= theta + armijo_sigma * inner_step * slope:
                    inner_ok = True
                    break
                inner_step *= armijo_beta

            if inner_ok:
                z_new, Fz_new, Phi_new, theta_new, step = (
                    cand, Fz_cand, Phi_cand, theta_cand, inner_step
                )
                accepted = True
                # Passo bom: relaxa o amortecimento na proxima iteracao.
                lm_mu = max(lm_mu * 0.5, 1e-12)
                break
            else:
                # Armijo falhou: se ja esgotou Newton, amortece mais o LM.
                if tentativa >= len(direcoes):
                    lm_mu *= 10.0

        if not accepted:
            return MCPResult(
                z, False, it, residual,
                "parou: nao achei passo de descida (provavel kink/singularidade)",
            )

        z = z_new
        Fz = Fz_new
        Phi_z = Phi_new
        theta = theta_new
        residual = float(np.linalg.norm(Phi_z))

        if verbose:
            print(
                f"  iter {it}: ||Phi|| = {residual:.6e}  step = {step:.3e}  "
                f"mu = {lm_mu:.2e}"
            )

        if residual <= tol:
            return MCPResult(z, True, it, residual, "convergiu (||Phi|| < tol)")

    return MCPResult(z, False, max_iter, residual, "atingiu max_iter sem convergir")


def solve_path(
    F_de_t: Callable[[float], MapF],
    z0: Sequence[float],
    lower: Optional[Sequence[float]] = None,
    upper: Optional[Sequence[float]] = None,
    n_steps: int = 10,
    adaptativo: bool = True,
    min_step: float = 1e-4,
    verbose: bool = False,
    **mcp_kwargs,
) -> MCPResult:
    """Homotopia/continuacao: resolve o MCP ao longo de t em [0, 1].

    O choque e parametrizado por t: F_de_t(t) devolve o mapeamento F do MCP no
    nivel de choque t (t=0 e o ponto de partida calibrado; t=1 e o choque cheio).
    A sequencia e resolvida com warm start (a solucao de um subpasso inicializa o
    seguinte). Se um subpasso nao converge e `adaptativo` e True, o passo e
    reduzido pela metade e tentado de novo, ate `min_step`. Tecnica importada do
    multi-step do GEMPACK (Harrison-Pearson 1996; formulacao-mcp.md secao 7).

    Argumentos:
        F_de_t: funcao t -> (mapeamento F). t varia em [0, 1].
        z0: ponto inicial em t=0.
        lower, upper: limites caixa, repassados a solve_mcp.
        n_steps: numero de subpassos uniformes iniciais (>= 1).
        adaptativo: se True, bisecciona o passo quando um subpasso falha.
        min_step: menor tamanho de passo (dt) admitido antes de desistir.
        verbose: imprime o progresso em t.
        **mcp_kwargs: repassados a solve_mcp (tol, max_iter, sparse, etc.).

    Retorna:
        MCPResult da solucao em t=1 (ou do ultimo t alcancado, com converged=False
        se a homotopia travou).
    """
    if n_steps < 1:
        raise ValueError("n_steps deve ser >= 1")

    z = np.asarray(z0, dtype=float).reshape(-1).copy()
    t = 0.0
    dt = 1.0 / n_steps
    total_iter = 0
    last_result: Optional[MCPResult] = None

    while t < 1.0 - 1e-12:
        t_next = min(1.0, t + dt)
        F_t = F_de_t(t_next)
        res = solve_mcp(F_t, z, lower=lower, upper=upper, **mcp_kwargs)
        total_iter += res.iterations

        if res.converged:
            z = res.z
            t = t_next
            last_result = res
            if verbose:
                print(
                    f"  t = {t:.4f}: convergiu em {res.iterations} iter, "
                    f"||Phi|| = {res.residual:.3e}"
                )
        elif adaptativo and dt > min_step:
            dt *= 0.5
            if verbose:
                print(f"  t = {t_next:.4f}: falhou, reduzindo dt para {dt:.4e}")
        else:
            if verbose:
                print(
                    f"  t = {t_next:.4f}: falhou e dt no minimo; homotopia parou."
                )
            return MCPResult(
                z,
                False,
                total_iter,
                res.residual,
                f"homotopia parou em t={t:.4f} (subpasso nao convergiu)",
            )

    if last_result is None:
        # n_steps==1 e ja em t=1 sem laco: resolve direto.
        res = solve_mcp(F_de_t(1.0), z, lower=lower, upper=upper, **mcp_kwargs)
        return res

    return MCPResult(
        z,
        last_result.converged,
        total_iter,
        last_result.residual,
        f"homotopia concluida ate t=1 ({total_iter} iter no total)",
    )
