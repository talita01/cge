"""Dimensoes (sets) do modelo EGC Brasil.

Porte do MBRA-FGV (GAMS/MPSGE) para Python. Regiao unica (Brasil nacional),
52 atividades/produtos, 2 fatores primarios, 11 familias por faixa de renda.

A ordem dos setores e preservada do arquivo de origem
(MBRA-FGV/04_model/sets.gms), porque a calibracao e os relatorios dependem
do alinhamento posicional com as matrizes de benchmark.

A dimensao regional existe como lista de um elemento ("BRA") de proposito: a
arquitetura ja trata regiao como eixo, para abrir em multirregional depois sem
reescrever o nucleo.
"""

from __future__ import annotations

# Regiao. Base: 1 regiao (Brasil agregado). Extensivel a N regioes.
REGIONS: list[str] = ["BRA"]

# Atividades / produtos (52). Ordem identica ao GAMS.
SECTORS: list[str] = [
    # agricultura (8)
    "a_arroz", "a_milho", "a_algod", "a_cana", "a_soja", "a_oplav", "a_laran", "a_cafe",
    # pecuaria e extrativismo vegetal (6, ordem original do GAMS)
    "p_bov", "p_leite", "p_suino", "p_aves", "f_extveg", "p_pesca",
    # extrativismo mineral (2)
    "e_extmin", "e_petro",
    # industria de alimentos e bebidas (15)
    "i_bov", "i_suino", "i_aves", "i_pesca", "i_leite", "i_acuc", "i_sucos",
    "i_oleos", "i_cafe", "i_arroz", "i_trigo", "i_racoes", "i_opalim", "i_beb", "i_beba",
    # transformacao / industria (11)
    "t_fumo", "t_text", "t_mad", "t_papel", "t_comb", "t_biocmb", "t_tran",
    "t_med", "t_msm", "t_adub", "t_elec",
    # servicos (10)
    "s_const", "s_comer", "s_trns", "s_trnsp", "s_srvpri", "s_srvpub",
    "s_edpub", "s_edpri", "s_spub", "s_spri",
]

# Subconjuntos setoriais (espelham os sets do GAMS)
AGRI: list[str] = ["a_arroz", "a_milho", "a_algod", "a_cana", "a_soja", "a_oplav", "a_laran", "a_cafe"]
PEC: list[str] = ["p_bov", "p_leite", "p_suino", "p_aves", "p_pesca"]
F_EXTVEG: list[str] = ["f_extveg"]
E_EXT: list[str] = ["e_extmin", "e_petro"]
IND: list[str] = [
    "i_bov", "i_suino", "i_aves", "i_pesca", "i_leite", "i_acuc", "i_sucos",
    "i_oleos", "i_cafe", "i_arroz", "i_trigo", "i_racoes", "i_opalim", "i_beb", "i_beba",
]
TRAN: list[str] = [
    "t_fumo", "t_text", "t_mad", "t_papel", "t_comb", "t_biocmb", "t_tran",
    "t_med", "t_msm", "t_adub", "t_elec",
]
SERV: list[str] = [
    "s_const", "s_comer", "s_trns", "s_trnsp", "s_srvpri", "s_srvpub",
    "s_edpub", "s_edpri", "s_spub", "s_spri",
]
AGROPEC: list[str] = AGRI + PEC

# Cesta basica (usada em cenarios de desoneracao). Do set cbas do GAMS.
CESTA_BASICA: list[str] = [
    "i_bov", "i_suino", "i_aves", "i_pesca", "i_leite", "i_acuc", "i_sucos",
    "i_oleos", "i_cafe", "i_arroz", "i_trigo", "i_beb",
]

# Fatores primarios
FACTORS: list[str] = ["cap", "lab"]

# Familias por faixa de renda (11). Agrupamento baixa/media/alta.
HOUSEHOLDS: list[str] = [f"F{i}" for i in range(1, 12)]
HH_LOW: list[str] = ["F1", "F2", "F3", "F4"]
HH_MID: list[str] = ["F5", "F6", "F7", "F8"]
HH_HIGH: list[str] = ["F9", "F10", "F11"]
HH_CLASS: dict[str, list[str]] = {"baixa": HH_LOW, "media": HH_MID, "alta": HH_HIGH}

# Indices posicionais, uteis para montar/ler arrays numpy
SECTOR_INDEX: dict[str, int] = {s: i for i, s in enumerate(SECTORS)}
HH_INDEX: dict[str, int] = {h: i for i, h in enumerate(HOUSEHOLDS)}
FACTOR_INDEX: dict[str, int] = {f: i for i, f in enumerate(FACTORS)}
REGION_INDEX: dict[str, int] = {r: i for i, r in enumerate(REGIONS)}

# Tamanhos
N_SECTORS = len(SECTORS)
N_FACTORS = len(FACTORS)
N_HOUSEHOLDS = len(HOUSEHOLDS)
N_REGIONS = len(REGIONS)
