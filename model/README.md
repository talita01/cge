# EGC Brasil em Python

Modelo de equilibrio geral computavel (EGC/CGE) do Brasil, reescrito em Python
puro (numpy/scipy/pandas) a partir do modelo MBRA-FGV, originalmente em
GAMS/MPSGE. Sem dependencia de GAMS nem do solver PATH.

## Objetivo

Um modelo base limpo e validado, parametrizado para receber choques arbitrarios,
cenarios e projecoes, com arquitetura preparada para abrir em multirregional.

## Decisoes de projeto

- **Motor:** o modelo e formulado como MCP (Mixed Complementarity Problem) em
  forma de share calibrado, seguindo a tradicao Rutherford/MPSGE documentada no
  acervo da area (`../`: mpsge.pdf, notas de MCP, PAEG). Resolucao em Python
  puro, sem GAMS nem PATH. Nao usar `scipy.optimize.root` ingenuo sobre um
  sistema quadrado: a complementaridade e tratada explicitamente (reformulacao
  NCP tipo Fischer-Burmeister + Newton, com homotopia para choques grandes).
- **Regiao:** Brasil agregado (1 regiao) na base. A dimensao regional ja existe
  como eixo no codigo para extensao multirregional.
- **Fundacao de dados:** MBRA-FGV nacional, 52 setores, dados IBGE diretos.
- **Validacao (o ponto central):** o modelo, com choque zero, deve reproduzir a
  SAM de benchmark de 2019 com residuo proximo de zero. Depois: homogeneidade de
  grau zero, lei de Walras, e comparacao contra resultados do GAMS.

## Local e dados

- Codigo (texto leve) vive aqui, dentro da area no vault, junto da biblioteca de
  referencia (`../*.pdf`) e da pasta `../../mip`.
- Dados pesados NAO sao duplicados para ca. O benchmark e construido lendo as
  fontes onde ja estao: a MIP (`../../mip/`, inclui IIOAS_BRUF_2019) e os dados
  do MBRA-FGV em `10_Projetos/Governo-de-Santa-Catarina/FGV-SC-modelos/MBRA-FGV/`.
  Caminhos de origem ficam configuraveis; so artefatos pequenos e regeneraveis
  (benchmark processado) sao gravados localmente.

## Origem (referencia, nao editar)

`Obsidian-Vault/10_Projetos/Governo-de-Santa-Catarina/FGV-SC-modelos/`
- `MBRA-FGV/` modelo nacional (fundacao deste port).
- `FGV-SC-Energia/` versao 2 regioes (SC + RBRA) com energia, emissoes e 11
  familias; referencia para os modulos de extensao.

## Estrutura

```
30_Areas/FGV-Bioeconomia/cge/
  *.pdf            # biblioteca de referencia (Rutherford/MPSGE, GEMPACK, PAEG)
  model/           # ESTE pacote
    src/cge/
      sets.py        # dimensoes: regioes, 52 setores, fatores, 11 familias  [pronto]
      parameters.py  # elasticidades GTAP v10                                 [pronto]
      dataprep.py    # MIP/IBGE + POF + renda -> SAM de benchmark            [a fazer]
      calibrate.py   # shares e escalas em forma de share calibrado          [a fazer]
      functions.py   # CES/CD/Leontief calibrado + NNCES aninhada            [pronto]
      model.py       # sistema MCP (forma NCP) F(z) perp z                   [a fazer]
      solve.py       # Newton semismooth + Fischer-Burmeister + homotopia    [pronto]
      scenarios.py   # API de choques                                        [a fazer]
      dynamics.py    # recursivo-dinamico + projecoes                        [a fazer]
      report.py      # PIB, emprego, consumo, eletricidade, emissoes         [a fazer]
    scripts/         # build_benchmark.py, run_baseline.py, run_scenario.py
    tests/           # replicacao do benchmark, homogeneidade, Walras, vs GAMS
    data/processed/  # benchmark calibrado (pequeno, regeneravel)
```
Dados brutos ficam na origem (`../../mip/`, `MBRA-FGV/`), nao aqui.

## Roteiro por fases

| Fase | Entrega | Validacao |
|------|---------|-----------|
| 0 Dados      | andaime + SAM de benchmark balanceada | contas fecham (oferta = demanda) |
| 1 Estatico   | reproduz o equilibrio de 2019 com choque zero | replicacao do benchmark, homogeneidade, Walras |
| 2 Choques    | API de choques + relatorios | reproduzir um cenario do GAMS |
| 3 Dinamico   | trajetoria 2019-2050, TFP endogena | reproduzir a trajetoria BAU |
| 4 Extensoes  | multirregional + emissoes/preco de carbono | comparacao por regiao |

## Uso (estagio atual)

```bash
python3 tests/test_sets.py
python3 tests/test_functions.py
python3 tests/test_solve.py
```
Nao depende de pytest (cada teste tem bloco __main__). 23 testes verdes.

## Estado: fase de fundacao concluida e verificada

- `functions.py` e `solve.py` implementados e validados, com verificacao
  adversarial das formulas contra as fontes (Rutherford). O solver foi validado
  contra gabarito independente: o transporte de Hitchcock-Koopmans resolvido como
  MCP bate (custo, fluxos e precos/duais) com o LP via scipy.optimize.linprog.
- Bug encontrado e corrigido: sinal errado no Jacobiano de Phi para variaveis de
  caixa (limite duplo, usadas em CET/fatores). Estava mascarado pelo fallback
  Levenberg-Marquardt. Ha agora teste de regressao (`test_jacobiano_phi_caixa`)
  que compara o Jacobiano analitico com diferencas finitas centrais.

## Pontos em aberto e riscos

1. Quatro setores (`i_beba`, `t_med`, `t_msm`, `s_trnsp`) nao tem elasticidade na
   tabela GTAP do MBRA e ficam como Leontief (elasticidade 0). Decidir na
   calibracao se e intencional ou lacuna a corrigir.
2. Risco de ambiente: o OneDrive ja serviu conteudo defasado de arquivo ao import
   do Python (corrigido reescrevendo o arquivo). Mitigacao: versionar em git e
   marcar a pasta como "manter sempre neste dispositivo" no OneDrive.
3. Jacobiano de F por diferencas finitas: para o modelo cheio (52 setores x 11
   familias) pode ficar lento e menos estavel que Jacobiano analitico. Observar
   na fase 1; trocar por derivada analitica/AD se necessario.
4. Lacunas de formulacao (ver docs/formulacao-mcp.md): CET com elasticidade
   finita, dinamica recursiva com TFP endogena, ambas a preencher fora da
   biblioteca de referencia.
