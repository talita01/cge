"""Parametros estruturais do modelo: elasticidades.

Valores transcritos da tabela elas0 em MBRA-FGV/04_model/sets.gms
(elasticidades GTAP v10, ano-base 2014):

    ESUBVA  elasticidade de substituicao no valor adicionado (capital, trabalho)
    ESUBD   elasticidade Armington entre bem domestico e importado
    ESUBM   elasticidade de substituicao entre fontes de importacao

Fidelidade ao original: a tabela do GAMS cobre 48 dos 52 setores. Quatro
setores nao aparecem (i_beba, t_med, t_msm, s_trnsp) e, no GAMS, recebem 0 por
omissao, o que equivale a Leontief (sem substituicao). Reproduzimos esse
comportamento via DEFAULT_ELAS, mas isso fica sinalizado para revisao na
calibracao: pode ser intencional ou lacuna a corrigir com a Talita.
"""

from __future__ import annotations

from .sets import SECTORS

# (esubva, esubd, esubm) por setor, GTAP v10 (2014). Fonte: sets.gms:292-339.
_ELAS_TABLE: dict[str, tuple[float, float, float]] = {
    "a_arroz":  (0.252, 4.801, 8.926),
    "a_milho":  (0.252, 1.300, 2.600),
    "a_algod":  (0.252, 2.500, 5.000),
    "a_cana":   (0.252, 2.700, 5.400),
    "a_soja":   (0.252, 2.450, 4.900),
    "a_oplav":  (0.252, 3.250, 6.500),
    "a_laran":  (0.252, 1.850, 3.700),
    "a_cafe":   (0.252, 3.250, 6.500),
    "p_bov":    (0.252, 2.000, 4.000),
    "p_leite":  (0.252, 3.650, 7.300),
    "p_suino":  (0.252, 1.300, 2.600),
    "p_aves":   (0.252, 1.300, 2.600),
    "f_extveg": (0.205, 3.051, 7.650),
    "p_pesca":  (0.200, 1.250, 2.500),
    "e_extmin": (0.200, 1.608, 3.189),
    "e_petro":  (0.200, 7.873, 15.924),
    "i_bov":    (1.120, 3.850, 7.700),
    "i_suino":  (1.120, 4.400, 8.800),
    "i_aves":   (1.120, 4.400, 8.800),
    "i_pesca":  (1.120, 4.400, 8.800),
    "i_leite":  (1.120, 3.650, 7.300),
    "i_acuc":   (1.120, 2.700, 5.400),
    "i_sucos":  (1.120, 1.150, 2.300),
    "i_oleos":  (1.120, 3.300, 6.600),
    "i_cafe":   (1.120, 1.150, 2.300),
    "i_arroz":  (1.120, 2.600, 5.200),
    "i_trigo":  (1.120, 2.600, 5.200),
    "i_racoes": (1.120, 2.000, 4.000),
    "i_opalim": (1.120, 2.000, 4.000),
    "i_beb":    (1.120, 1.150, 2.300),
    "t_fumo":   (1.260, 3.626, 7.479),
    "t_text":   (1.260, 3.784, 7.588),
    "t_mad":    (1.260, 3.400, 6.800),
    "t_papel":  (1.260, 2.950, 5.900),
    "t_comb":   (1.260, 2.100, 4.200),
    "t_biocmb": (1.260, 2.100, 4.200),
    "t_tran":   (1.260, 3.626, 7.479),
    "t_adub":   (1.260, 3.626, 7.479),
    "t_elec":   (1.260, 2.800, 5.600),
    "s_const":  (1.400, 1.900, 3.800),
    "s_comer":  (1.680, 1.900, 3.800),
    "s_trns":   (1.680, 1.900, 3.800),
    "s_srvpri": (1.295, 1.900, 3.800),
    "s_srvpub": (1.260, 1.900, 3.800),
    "s_edpub":  (1.260, 1.900, 3.800),
    "s_edpri":  (1.260, 1.900, 3.800),
    "s_spub":   (1.260, 1.900, 3.800),
    "s_spri":   (1.260, 1.900, 3.800),
}

# Setores sem elasticidade na tabela GTAP. No GAMS recebem 0 (Leontief).
SECTORS_SEM_ELAS: list[str] = [s for s in SECTORS if s not in _ELAS_TABLE]

# Default para setores omissos, reproduzindo o comportamento do GAMS.
DEFAULT_ELAS: tuple[float, float, float] = (0.0, 0.0, 0.0)


def esubva(sector: str) -> float:
    """Elasticidade de substituicao capital-trabalho no valor adicionado."""
    return _ELAS_TABLE.get(sector, DEFAULT_ELAS)[0]


def esubd(sector: str) -> float:
    """Elasticidade Armington domestico-importado."""
    return _ELAS_TABLE.get(sector, DEFAULT_ELAS)[1]


def esubm(sector: str) -> float:
    """Elasticidade de substituicao entre fontes de importacao."""
    return _ELAS_TABLE.get(sector, DEFAULT_ELAS)[2]


def elasticities_array():
    """Devolve (esubva, esubd, esubm) como tres arrays numpy alinhados a SECTORS."""
    import numpy as np

    va = np.array([esubva(s) for s in SECTORS], dtype=float)
    d = np.array([esubd(s) for s in SECTORS], dtype=float)
    m = np.array([esubm(s) for s in SECTORS], dtype=float)
    return va, d, m
