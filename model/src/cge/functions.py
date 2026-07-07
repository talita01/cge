"""Funcoes economicas em forma de share calibrado (estilo Rutherford/MPSGE).

Implementa custo unitario e demanda compensada (Shephard) de tecnologias e
preferencias CES, na "calibrated share form": as funcoes recebem demandas,
precos de referencia e elasticidade, e reproduzem o benchmark por construcao
(em pi=pibar, y=ybar resulta C=Cbar e x_i=xbar_i).

Fonte das formulas: Rutherford, "CES Preferences and Technology: A Practical
Introduction" (mpsge.pdf), p. 92-96. Conferidas contra as imagens das paginas.

Convencao de notacao (a barra do texto vira sufixo "bar"):
    pibar_i, xbar_i  precos e quantidades de referencia do insumo i
    Cbar             custo de referencia, Cbar = sum_i pibar_i*xbar_i
    theta_i          share de valor de referencia, theta_i = pibar_i*xbar_i/Cbar
    sigma            elasticidade de substituicao (sigma>=0)
    y, ybar          nivel de atividade corrente e de referencia

Casos limite (sigma=1 Cobb-Douglas, sigma=0 Leontief) sao ramos separados, e
nao a formula geral avaliada no limite, porque a forma geral tem 1/(1-sigma) e
e singular em sigma=1.

Sem dependencias alem de numpy.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence, Union

import numpy as np

# Tolerancia para detectar sigma proximo de 1 e cair no ramo Cobb-Douglas,
# evitando 1/(1-sigma) -> infinito na forma geral.
_SIGMA_UM_TOL = 1e-6


def _como_array(v: Sequence[float] | np.ndarray) -> np.ndarray:
    """Converte a entrada num array float 1-D, sem copiar quando ja for adequado."""
    return np.asarray(v, dtype=float).ravel()


# ---------------------------------------------------------------------------
# CES de nivel unico, n insumos
# ---------------------------------------------------------------------------

def custo_ces(
    pi: Sequence[float] | np.ndarray,
    pibar: Sequence[float] | np.ndarray,
    xbar: Sequence[float] | np.ndarray,
    sigma: float,
) -> float:
    """Custo unitario CES calibrado C(pi).

    Forma geral (mpsge.pdf p.92), com Cbar = sum_i pibar_i*xbar_i e
    theta_i = pibar_i*xbar_i/Cbar:

        C(pi) = Cbar * ( sum_i theta_i*(pi_i/pibar_i)^(1-sigma) )^(1/(1-sigma))

    Ramos separados:
        sigma=1 (Cobb-Douglas): C = Cbar * prod_i (pi_i/pibar_i)^theta_i
        sigma=0 (Leontief):     C = sum_i xbar_i*pi_i

    Em pi=pibar resulta C=Cbar para qualquer sigma (replicacao do benchmark).
    """
    if sigma < 0.0:
        raise ValueError(f"sigma deve ser >= 0 (elasticidade de substituicao); recebido {sigma}")
    pi = _como_array(pi)
    pibar = _como_array(pibar)
    xbar = _como_array(xbar)

    valor = pibar * xbar          # valor de referencia por insumo
    Cbar = float(valor.sum())
    razao = pi / pibar            # pi_i / pibar_i

    if sigma == 0.0:
        # Leontief: proporcoes fixas, custo e combinacao linear dos precos.
        return float((xbar * pi).sum())

    if abs(sigma - 1.0) < _SIGMA_UM_TOL:
        # Cobb-Douglas: media geometrica das razoes de preco ponderada por theta.
        theta = valor / Cbar
        return Cbar * float(np.prod(razao ** theta))

    theta = valor / Cbar
    expoente = 1.0 - sigma
    soma = float((theta * razao ** expoente).sum())
    return Cbar * soma ** (1.0 / expoente)


def demanda_ces(
    pi: Sequence[float] | np.ndarray,
    pibar: Sequence[float] | np.ndarray,
    xbar: Sequence[float] | np.ndarray,
    sigma: float,
    y: float = 1.0,
    ybar: float = 1.0,
) -> np.ndarray:
    """Demanda compensada CES por insumo, x_i(pi, y) (lema de Shephard).

    Forma geral (mpsge.pdf p.93):

        x_i = xbar_i * (y/ybar) * ( C(pi)/Cbar * pibar_i/pi_i )^sigma

    Ramos separados:
        sigma=1 (Cobb-Douglas): x_i = xbar_i*(y/ybar)*(C/Cbar)*(pibar_i/pi_i)
        sigma=0 (Leontief):     x_i = xbar_i*(y/ybar)   (independe de preco)

    Devolve um array alinhado a pi. Em pi=pibar e y=ybar resulta x_i=xbar_i.
    """
    if sigma < 0.0:
        raise ValueError(f"sigma deve ser >= 0 (elasticidade de substituicao); recebido {sigma}")
    pi = _como_array(pi)
    pibar = _como_array(pibar)
    xbar = _como_array(xbar)
    escala = y / ybar

    if sigma == 0.0:
        # Leontief: quantidades fixas, so escalam com o nivel de atividade.
        return xbar * escala

    C = custo_ces(pi, pibar, xbar, sigma)
    Cbar = float((pibar * xbar).sum())

    if abs(sigma - 1.0) < _SIGMA_UM_TOL:
        # Cobb-Douglas: share de gasto constante => x_i ~ (C/Cbar)*(pibar_i/pi_i).
        return xbar * escala * (C / Cbar) * (pibar / pi)

    return xbar * escala * (C / Cbar * pibar / pi) ** sigma


# ---------------------------------------------------------------------------
# NNCES aninhada (arvore de nodos)
# ---------------------------------------------------------------------------
# Generalizacao recursiva da forma de dois niveis de mpsge.pdf p.95-96.
# Cada folha e um insumo (pibar_i, xbar_i); cada nodo agrega filhos (folhas ou
# outros nodos) com sua elasticidade. Cada agregado entra no nivel acima como
# se fosse um insumo, com indice de preco proprio (normalizado a 1 no benchmark)
# e valor de referencia igual a soma dos valores dos filhos. Para 2 niveis isso
# reproduz exatamente p_k, C e x_i do livro (verificado no teste 6).


@dataclass
class Leaf:
    """Folha da arvore NNCES: um insumo elementar.

    Atributos:
        nome   rotulo do insumo (usado para somar demanda por folha)
        pibar  preco de referencia
        xbar   quantidade de referencia
    """

    nome: str
    pibar: float
    xbar: float

    @property
    def valor(self) -> float:
        """Valor de referencia pibar*xbar (entra no share do nodo pai)."""
        return self.pibar * self.xbar


@dataclass
class NestNode:
    """Nodo agregador da arvore NNCES.

    Atributos:
        sigma     elasticidade de substituicao entre os filhos deste nodo
        filhos    lista de Leaf ou NestNode (os insumos do agregado)
        nome      rotulo opcional do agregado
    """

    sigma: float
    filhos: list[Union["NestNode", Leaf]] = field(default_factory=list)
    nome: str = ""

    def __post_init__(self) -> None:
        if self.sigma < 0.0:
            raise ValueError(
                f"sigma do nodo {self.nome!r} deve ser >= 0; recebido {self.sigma}"
            )

    @property
    def valor(self) -> float:
        """Valor de referencia do agregado: soma dos valores dos filhos.

        E o Cbar do nodo. Como insumo do nivel acima, com indice de preco
        normalizado a 1 no benchmark, este e o "pibar*xbar" do agregado.
        """
        return sum(f.valor for f in self.filhos)


# Tipo: vetor de precos de folhas indexado por nome.
Precos = dict


def _precos_folhas(no: Union[NestNode, Leaf], pi: Precos) -> None:
    """Verificacao auxiliar: garante que toda folha tem preco em pi."""
    if isinstance(no, Leaf):
        if no.nome not in pi:
            raise KeyError(f"falta preco da folha {no.nome!r} em pi")
        return
    for f in no.filhos:
        _precos_folhas(f, pi)


def indice_preco(no: Union[NestNode, Leaf], pi: Precos) -> float:
    """Indice de preco do agregado, normalizado a 1 no benchmark.

    Recursivo. Para uma folha, devolve a razao pi_i/pibar_i (preco relativo do
    insumo, que e 1 no benchmark). Para um nodo, agrega os indices de preco dos
    filhos com a forma de share calibrado e elasticidade do nodo:

        p(no) = ( sum_c omega_c * p_c^(1-sigma) )^(1/(1-sigma))

    onde omega_c = valor_c / valor_no e p_c = indice_preco do filho c. Isto e a
    forma de C(pi)/Cbar de nivel unico, com os agregados-filhos no papel de
    insumos (precos de referencia unitarios). Para 2 niveis coincide com p_k e
    com C(pi)/Cbar de mpsge.pdf p.95. Ramos separados para sigma=1 e sigma=0.
    """
    if isinstance(no, Leaf):
        return pi[no.nome] / no.pibar

    valor_no = no.valor
    p_filhos = np.array([indice_preco(f, pi) for f in no.filhos], dtype=float)
    omega = np.array([f.valor / valor_no for f in no.filhos], dtype=float)
    sigma = no.sigma

    if sigma == 0.0:
        # Leontief no agregado: indice de preco = media de Leontief = sum omega*p.
        return float((omega * p_filhos).sum())

    if abs(sigma - 1.0) < _SIGMA_UM_TOL:
        # Cobb-Douglas: media geometrica ponderada por omega.
        return float(np.prod(p_filhos ** omega))

    expoente = 1.0 - sigma
    soma = float((omega * p_filhos ** expoente).sum())
    return soma ** (1.0 / expoente)


def custo(no: Union[NestNode, Leaf], pi: Precos) -> float:
    """Custo unitario do agregado: Cbar do nodo vezes seu indice de preco.

    custo(no, pi) = no.valor * indice_preco(no, pi). Em pi=pibar (todas as
    razoes 1) o indice e 1 e o custo e o valor de referencia Cbar do nodo.
    """
    return no.valor * indice_preco(no, pi)


def _acumula_demanda(
    no: Union[NestNode, Leaf],
    pi: Precos,
    fator: float,
    out: dict,
) -> None:
    """Propaga o nivel de atividade do nodo para baixo e acumula a demanda-folha.

    `fator` e o nivel de atividade do agregado corrente, z_no = (custo/valor)
    acumulado dos niveis acima (z do topo = y/ybar). Para cada filho c com
    elasticidade sigma do nodo, a demanda do filho escala por

        z_c = z_no * ( p_no * 1 / p_c )^sigma

    seguindo x_i = xbar_i * sum_k z_k (p_k * pibar_i/pi_i)^sigma de p.95, em que
    aqui p_no e o p_k do nest e p_c/pi_i sao os precos relativos dos filhos. Numa
    folha, z_c multiplicado por xbar_c e a demanda compensada do insumo, somada
    sobre todos os nests em que a folha entra.
    """
    if isinstance(no, Leaf):
        out[no.nome] = out.get(no.nome, 0.0) + fator * no.xbar
        return

    p_no = indice_preco(no, pi)
    sigma = no.sigma
    for f in no.filhos:
        p_c = indice_preco(f, pi)
        if sigma == 0.0:
            # Leontief: proporcoes fixas, repassa o nivel sem resposta a preco.
            z_c = fator
        else:
            # Substituicao CES dentro do nest: (p_no/p_c)^sigma.
            z_c = fator * (p_no / p_c) ** sigma
        _acumula_demanda(f, pi, z_c, out)


def demanda(
    no: Union[NestNode, Leaf],
    pi: Precos,
    y: float = 1.0,
    ybar: float = 1.0,
) -> dict:
    """Demanda compensada por insumo-folha do agregado NNCES.

    Devolve dict {nome_folha: quantidade}, somando sobre os nests em que cada
    insumo entra. Em pi=pibar e y=ybar reproduz xbar de cada folha. Homogenea de
    grau 0 nos precos (indices de preco sao razoes pi/pibar).

    O nivel inicial repassado a arvore e y/ybar (a demanda do topo escala com o
    nivel de atividade, como em x_i = xbar_i*(y/ybar)*...).
    """
    _precos_folhas(no, pi)
    out: dict = {}
    _acumula_demanda(no, pi, y / ybar, out)
    return out


# ---------------------------------------------------------------------------
# Derivada por diferencas finitas (para os testes de Shephard)
# ---------------------------------------------------------------------------

def derivada_parcial(
    f: Callable[[np.ndarray], float],
    x: Sequence[float] | np.ndarray,
    i: int,
    h: float = 1e-6,
) -> float:
    """Derivada parcial de f em relacao a x[i] por diferenca central.

    df/dx_i ~ ( f(x + h*e_i) - f(x - h*e_i) ) / (2h). O passo h e relativo a
    escala de x[i] (h efetivo = h*max(1,|x_i|)) para nao perder precisao quando
    o componente e grande. Usada para checar o lema de Shephard: demanda_ces
    deve igualar dC/dpi_i.
    """
    x = _como_array(x).copy()
    passo = h * max(1.0, abs(x[i]))
    xp = x.copy()
    xm = x.copy()
    xp[i] += passo
    xm[i] -= passo
    return (f(xp) - f(xm)) / (2.0 * passo)
