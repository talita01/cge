"""Verificacao da fidelidade dos sets e parametros ao MBRA-FGV (GAMS).

Roda sem dependencias externas (so a stdlib + o pacote cge).
Use: python -m pytest, ou python tests/test_sets.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from cge import sets, parameters  # noqa: E402


def test_contagem_setores():
    # A leitura direta do GAMS confirma 52 atividades, nao 55.
    assert sets.N_SECTORS == 52
    assert len(set(sets.SECTORS)) == 52, "ha setor duplicado"


def test_subconjuntos_cobrem_todos_os_setores():
    cobertos = set(
        sets.AGRI + sets.PEC + sets.F_EXTVEG + sets.E_EXT
        + sets.IND + sets.TRAN + sets.SERV
    )
    assert cobertos == set(sets.SECTORS), (
        "subconjuntos setoriais nao particionam SECTORS: "
        f"faltando={set(sets.SECTORS) - cobertos}, sobrando={cobertos - set(sets.SECTORS)}"
    )


def test_tamanhos_subconjuntos():
    assert len(sets.AGRI) == 8
    assert len(sets.PEC) == 5
    assert len(sets.E_EXT) == 2
    assert len(sets.IND) == 15
    assert len(sets.TRAN) == 11
    assert len(sets.SERV) == 10


def test_familias_e_fatores():
    assert sets.N_HOUSEHOLDS == 11
    assert sets.HH_LOW + sets.HH_MID + sets.HH_HIGH == sets.HOUSEHOLDS
    assert sets.FACTORS == ["cap", "lab"]


def test_elasticidades_setores_omissos():
    # Fidelidade: 4 setores nao tem elasticidade na tabela GTAP do GAMS.
    assert set(parameters.SECTORS_SEM_ELAS) == {"i_beba", "t_med", "t_msm", "s_trnsp"}
    for s in parameters.SECTORS_SEM_ELAS:
        assert parameters.esubva(s) == 0.0
        assert parameters.esubd(s) == 0.0


def test_elasticidades_valores_conhecidos():
    # Pontos de verificacao contra sets.gms.
    assert parameters.esubd("e_petro") == 7.873
    assert parameters.esubm("e_petro") == 15.924
    assert parameters.esubva("a_arroz") == 0.252
    assert parameters.esubva("s_comer") == 1.680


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
    print(f"\n{len(fns) - falhas}/{len(fns)} testes passaram")
    sys.exit(1 if falhas else 0)
